"""Owner only. Build from explicitly named inputs. Never copy the workspace."""
import json
import re
import shutil
import sys
from itertools import islice
from pathlib import Path
from zipfile import ZipFile, ZIP_STORED, ZIP_DEFLATED

from .protocol import ROOT, TAG, digest, read, write

DEST = ROOT / "transfer/bench"
MODULES = {
    "baseline": "catalog data encode image search store",
    "compression": "codec index build retrieve structure ingest",
    "experiments": "accuracy capacity common latency live report suite",
    "hardware": "protocol worker run validate power",
}
MODELS = {
    ("ModernVBERT--colmodernvbert-merged", "a8b921f15ec3c8ba4264d40e1dbd7d77ea1336f0"):
    "tokenizer.json 2_Normalize/config.json chat_template.jinja sentence_bert_config.json "
    "config_sentence_transformers.json processor_config.json 1_Dense/model.safetensors "
    "1_Dense/config.json preprocessor_config.json 3_MultiVectorMask/config.json modules.json "
    "model.safetensors tokenizer_config.json config.json additional_chat_templates/sentence_transformers.jinja special_tokens_map.json",
    ("google--siglip-base-patch16-224", "7fd15f0689c79d79e38b1c2e2e2370a7bf2761ed"):
    "tokenizer.json spiece.model preprocessor_config.json model.safetensors tokenizer_config.json "
    "config.json special_tokens_map.json",
}


def copy(rel):
    src = ROOT / rel
    resolved = src.resolve(strict=True)
    if resolved != src and not ("/snapshots/" in str(src) and
                                resolved.parent == Path(str(src).split("/snapshots/")[0]) / "blobs"):
        raise ValueError("Unexpected symlink")
    target = DEST / rel
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src, target)


def inputs():
    from baseline.data import rows, image_id, load_split, verify
    from baseline.catalog import SPLITS
    from compression.build import variants
    DEST.mkdir(parents=True, exist_ok=False)
    for name, spec in SPLITS.items():
        base = Path("artifacts/phase2") / name
        for f in ["corpus", "queries", "qrels", "dataset"]:
            copy(base / (f + ".json"))
        for kind in ["pages", "queries"]:
            folder = base / "full-cuda" / kind
            copy(folder / "index.json")
            for i in range(len(read(ROOT / folder / "index.json")["parts"])):
                copy(folder / f"{i:05}.npy")
        photo = name == "flickr30k"
        track, dim = ("image", 768) if photo else ("document", 128)
        for kind in (["pages", "queries"] if photo else ["pages"]):
            for codec in variants(track, dim):
                folder = Path("artifacts/phase3") / TAG / name / kind / codec.name
                copy(folder / "config.json")
                copy(folder / "HEAD")
                for v in range(1, read(ROOT / folder / "HEAD")["version"] + 1):
                    copy(folder / f"{v:08}.seg")
        # The original B0 binding needs only these fields, not local runtime logs.
        folder = Path("results/phase2") / name
        comp = read(DEST / "artifacts/phase3" / TAG / name / "pages/int8/config.json")["source"]["comparison"]
        if not re.fullmatch(r"B0-comparison-\d+\.json", comp):
            raise ValueError(comp)
        pair = read(ROOT / folder / comp)
        (DEST / folder).mkdir(parents=True)
        write(DEST / folder / comp, {k: pair[k] for k in ("passed", "devices", "runs")})
        for run in pair["runs"]:
            if not re.fullmatch(r"B0-(cpu|cuda)-\d+", run):
                raise ValueError(run)
            for file in (["rankings.json", "reverse_rankings.json"] if photo else ["rankings.json"]):
                copy(folder / run / file)
        cpu = folder / pair["runs"][1] / "run.json"
        info = read(ROOT / cpu)
        write(DEST / cpu, {k: info[k] for k in ("pages", "queries", "stored", "dataset_revision")})
        if name in ("arxivqa", "flickr30k"):
            src = ROOT / base / "source"
            verify(src / "corpus.parquet", spec.files["corpus"])
            corpus = load_split(ROOT / base)[0]
            out = DEST / "arrivals" / name
            out.mkdir(parents=True)
            for i, row in enumerate(islice(rows(src, "corpus"), 160 if photo else 136)):
                if i >= 128 or (not photo and i in (16, 17)):
                    key = image_id(row)
                    if key != list(corpus)[i] or not key.isdecimal():
                        raise ValueError("Arrival mismatch")
                    (out / key).write_bytes(row["image"]["bytes"])
                    if digest(out / key) != corpus[key]["sha256"]:
                        raise ValueError("Arrival checksum")
    for (model, revision), files in MODELS.items():
        for file in files.split():
            copy(Path(".cache/huggingface/hub") / ("models--" + model) / "snapshots" / revision / file)
    # Only E1 gold rankings and the expected workload IDs are needed.
    runs = read(ROOT / "phase4_results/runs.json")["suites"]
    known = {p: h for h,p in (s.split("  ") for s in (ROOT/"phase4_results/checksums.sha256").read_text().splitlines())}
    refs = {}
    for stage in ("E1","E2","E3","E4","E5"):
        base = Path("results/phase4") / runs[stage]
        plan = read(ROOT/base/"manifest.json")
        for i,cfg in enumerate(plan["jobs"]):
            rel = base/f"{i:03}"
            def checked(file):
                p = rel/file
                if digest(ROOT/p) != known[str(p)]:
                    raise ValueError(p)
                return ROOT/p
            d = read(checked("run.json"))
            if stage=="E1":
                copy(checked("raw.jsonl").relative_to(ROOT))
            refs[stage+":"+str(i)] = {k:d[k] for k in ("config","queries","candidates","methods","query_ids","incoming_ids","warmup_ids","sizes","capacity","payload_ends","order","base_version") if k in d}
    write(DEST/"reference.json",dict(suite=runs["E1"],jobs=refs))
    copy("hardware/requirements.lock")
    paths = sorted(p for p in DEST.rglob("*") if p.is_file())
    write(DEST/"inputs.json",{str(p.relative_to(DEST)):digest(p) for p in paths})
    print("Fixed inputs",len(paths),sum(p.stat().st_size for p in paths),digest(DEST/"inputs.json"))


def code():
    for folder, names in MODULES.items():
        for name in ["__init__", *names.split()]:
            copy(f"{folder}/{name}.py")
    copy("scripts/_probe.py")
    copy("hardware/setup.sh")
    copy("hardware/wheels.txt")
    copy("hardware/README.md")
    names = [f"{folder}/{n}.py" for folder, names in MODULES.items()
             for n in ["__init__", *names.split()]] + ["scripts/_probe.py"]
    write(DEST/"code.json",{n:digest(DEST/n) for n in names})


def bundle():
    paths = [*read(DEST/"inputs.json"), *read(DEST/"code.json"),
             "inputs.json", "code.json", "hardware/setup.sh", "hardware/README.md", "hardware/wheels.txt"]
    out = DEST.parent/"Phase7A1.zip"
    with ZipFile(out, "x", allowZip64=True) as z:
        for name in sorted(paths):
            p = DEST/name
            if p.is_symlink() or not p.resolve().is_relative_to(DEST):
                raise ValueError(name)
            if p.suffix in (".json",".jsonl",".py",".md",".sh",".lock",".jinja"):
                if re.search(rb"/home/[^ /]+/|hf_[a-zA-Z0-9]{20,}|BEGIN [A-Z ]*PRIVATE KEY",p.read_bytes()):
                    raise ValueError("Inspect "+name)
            z.write(p,"bench/"+name,compress_type=ZIP_STORED if p.suffix in (".safetensors",".npy",".seg") else ZIP_DEFLATED)
    out.with_suffix(".sha256").write_text(digest(out)+"  "+out.name+"\n")
    print(len(paths),out.stat().st_size)


if __name__=="__main__":
    {"inputs":inputs,"code":code,"bundle":bundle}[sys.argv[1]]()
