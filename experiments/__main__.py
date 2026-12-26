import sys,time,traceback
from tempfile import TemporaryDirectory
from pathlib import Path
from .common import OUT,Record


def execute(root,job,settings):
    r=Record(root,dict(job=job,**settings))
    print(root,flush=True)
    try:
        r.start()
        with TemporaryDirectory(dir=root) as tmp:
            if job in ("pilot","E5","E4"):
                from .live import live
                live(r,Path(tmp),**settings)
            else:
                raise ValueError(job)
        r.data["status"]="passed"
    except Exception:
        r.data.update(status="failed",error=traceback.format_exc())
        raise
    finally:
        r.events.close()
        r.save()


if __name__=="__main__":
    if sys.argv[1:]==["pilot"]:
        execute(OUT/f"pilot-{time.time_ns()}","pilot",dict(label="int8",mode="high",initial=16,nq=10,nadd=2,q_ms=200,add_ms=500))
