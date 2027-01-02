"""Sequential controller. Run from the extracted bench directory."""
import argparse
import importlib.metadata as metadata
import json
import os
import platform
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from .power import monitor
from .protocol import ROOT, TAG, digest, read, schedule, verified_inputs, write


def configure():
    if sys.version_info[:2] != (3,12) or sys.platform!="linux" or platform.machine()!="x86_64":
        raise SystemExit("Use Python 3.12 in x86-64 Linux or WSL2 Ubuntu 24.04")
    if "microsoft" in platform.release().lower() and not Path("/dev/dxg").exists():
        raise SystemExit("WSL GPU bridge missing. Check WSL2 and Windows driver.")
    if str(ROOT).startswith("/mnt/") or shutil.disk_usage(ROOT).free<2**30:
        raise SystemExit("Use the Linux home directory with at least 1 GiB free")
    for s in (ROOT/"hardware/requirements.lock").read_text().splitlines():
        k,v=s.split("==")
        if metadata.version(k)!=v:
            raise SystemExit(f"Expected {s}. Run setup again.")
    for name in ("PYTHONPATH","HF_HUB_CACHE","HUGGINGFACE_HUB_CACHE","TRANSFORMERS_CACHE",
                 "SENTENCE_TRANSFORMERS_HOME","PYTORCH_CUDA_ALLOC_CONF","PYTORCH_ALLOC_CONF",
                 "CUDA_VISIBLE_DEVICES","TORCH_ALLOW_TF32_CUBLAS_OVERRIDE","CUDA_LAUNCH_BLOCKING"):
        os.environ.pop(name,None)
    os.environ.update(HF_HOME=str(ROOT/".cache/huggingface"), HF_HUB_OFFLINE="1",
                      HF_HUB_DISABLE_TELEMETRY="1", HF_HUB_DISABLE_IMPLICIT_TOKEN="1",
                      OMP_NUM_THREADS="4",MKL_NUM_THREADS="4",OPENBLAS_NUM_THREADS="1",
                      PYTHONHASHSEED="42",PHASE3_RUN=TAG,TOKENIZERS_PARALLELISM="false",
                      NVIDIA_TF32_OVERRIDE="0",PYTHONNOUSERSITE="1")


def sensors():
    try:
        import pynvml as nv
        nv.nvmlInit()
        h=nv.nvmlDeviceGetHandleByIndex(0)
    except Exception:
        return lambda: {}
    def sample():
        readings={}
        for k,fn in (("power_mw",nv.nvmlDeviceGetPowerUsage),
                     ("temperature_c",lambda h:nv.nvmlDeviceGetTemperature(h,nv.NVML_TEMPERATURE_GPU)),
                     ("sm_mhz",lambda h:nv.nvmlDeviceGetClockInfo(h,nv.NVML_CLOCK_SM)),
                     ("used",lambda h:nv.nvmlDeviceGetMemoryInfo(h).used)):
            try:
                readings[k]=fn(h)
            except nv.NVMLError:
                readings[k]=None
        return readings
    return sample


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--pilot-only",action="store_true")
    args=parser.parse_args()
    configure()
    print("Checking pinned inputs and code...",flush=True)
    inputs=verified_inputs()
    code=read(ROOT/"code.json")
    if any(digest(ROOT/k)!=v for k,v in code.items()):
        raise SystemExit("Changed code. Extract a clean copy.")
    plan=schedule()
    if args.pilot_only:
        plan=plan[:1]
    started=datetime.now(timezone.utc)
    folder=ROOT/"trials"/started.strftime("%Y%m%dT%H%M%S%fZ")
    folder.mkdir(parents=True)
    write(folder/"plan.json",plan)
    info=dict(start=started.isoformat(),inputs=inputs,code=code,results=[],status="running",
              pilot_only=args.pilot_only)
    write(folder/"session.json",info)
    print("Local records:",folder.relative_to(ROOT),flush=True)
    sensor=sensors()
    failed=False
    power_lost=False
    with monitor() as mains, (folder/"telemetry.jsonl").open("x",buffering=1) as metrics:
        for i,(stage,block,cfg) in enumerate(plan):
            if mains() is False:
                power_lost=True
                break
            key=f"{i:03}"
            print(f"{i+1}/{len(plan)}",stage,block,cfg.get("name",""),cfg.get("label",""),cfg.get("mode",""),flush=True)
            tick=time.monotonic()
            with (folder/(key+".log")).open("x") as log:
                with subprocess.Popen([sys.executable,"-B","-m","hardware.worker",str(folder/key)],
                                      cwd=ROOT,stdout=log,stderr=subprocess.STDOUT) as job:
                    while True:
                        ac=mains()
                        metrics.write(json.dumps(dict(job=i,seconds=time.monotonic()-tick,
                                                      ac_online=ac,**sensor()))+"\n")
                        if ac is False:
                            power_lost=True
                            job.terminate()
                            exit_code=job.wait()
                            break
                        try:
                            exit_code=job.wait(timeout=5)
                            break
                        except subprocess.TimeoutExpired:
                            continue
            info["results"].append(dict(job=i,exit=exit_code,seconds=time.monotonic()-tick))
            write(folder/"session.json",info)
            if power_lost or mains() is False:
                power_lost=True
                break
            if exit_code:
                print(f"Job failed. Local details in {key}.log",flush=True)
                failed=True
                if stage=="pilot":
                    break
    if power_lost:
        print("AC loss detected. This session is ineligible. Restore AC and rerun.", flush=True)
        write(folder/"RERUN_REQUIRED.json",dict(reason="AC loss",exclude_from_comparison=True))
        failed=True
    info["status"]="failed" if failed else "complete"
    info["end"]=datetime.now(timezone.utc).isoformat()
    write(folder/"session.json",info)
    from .validate import export
    export(folder)
    if failed:
        raise SystemExit(1)


if __name__=="__main__":
    main()
