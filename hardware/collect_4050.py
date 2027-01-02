"""Run in the original WSL bench directory. No CUDA, installation or rerun."""
import hashlib
import json
import re
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

TRIAL = '20270102T035049224205Z'
PROJECTION = '2e7a6540338a4c385e916b0ef07ed56551edd33b7f9df894088974940a00347e'
ORIGINAL = '896400c33cc3ca02c80d9a701c3c5483482fe1a308ae92b602a17828ad8d2148'
VISIBLE = 'status config failure before after block'.split()
FIELDS = set(VISIBLE) | set("""
b0_changed base_version candidate_block candidates capacity compute_capability controlled
cpu cpu_control cuda_build device driver duration final_bytes final_count final_version gpu
host_ram_bytes incoming_ids initial_bytes inserts ips measured methods native_probe order os
overlapping_queries packages payload_ends phase3_run platform processors python qps queries
query_block query_ids scoring seed sizes source sources streams timestamp torch_threads
vram_bytes warm warmup_ids""".split())


def encode(data):
    return json.dumps(data, sort_keys=True, indent=2, allow_nan=False).encode()


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def redacted(run):
    return encode({k: run.get(k) for k in VISIBLE})


def fingerprint(parts):
    return sha(json.dumps(parts, sort_keys=True).encode())


def collect(folder):
    """Hash every visible trial record and collect only needed run fields."""
    if folder.is_symlink() or (folder/'RERUN_REQUIRED.json').exists():
        raise ValueError('Unsafe or excluded trial')
    def load(name):
        p = folder/name
        if p.is_symlink() or p.parent.is_symlink() or not p.is_file():
            raise ValueError('Missing or unsafe trial file ' + name)
        return p.read_bytes()

    parts = {name: sha(load(name)) for name in ('session.json','plan.json','telemetry.jsonl')}
    records = {}
    for i in range(124):
        raw, meta = f'{i:03}/raw.jsonl', f'{i:03}/run.json'
        parts[raw] = sha(load(raw))
        run = json.loads(load(meta))
        parts[meta] = sha(redacted(run))
        if run.get('status')!='passed' or not run.get('gpu') or not run.get('packages'):
            raise ValueError('Missing full completed record ' + meta)
        blob = encode({k:v for k,v in run.items() if k in FIELDS})
        if re.search(rb'/home/|/mnt/|[a-z]:\\\\|hf_[a-z0-9]{20,}|PRIVATE KEY|password|bearer ',blob,re.I):
            raise ValueError('Unsafe metadata field in ' + meta)
        records[meta] = blob
    return fingerprint(parts), records


def main():
    root = Path.cwd()
    key, records = collect(root/'trials'/TRIAL)
    if key != PROJECTION:
        raise ValueError('Trial differs from the returned archive. Nothing exported.')
    metadata = dict(trial=TRIAL, original_sha256=ORIGINAL, projection=key,
                    checksums={k:sha(v) for k,v in records.items()})
    (root/'exports').mkdir(exist_ok=True)
    path = root/'exports'/f'metadata-{TRIAL}.zip'
    with ZipFile(path, 'x', compression=ZIP_DEFLATED) as z:
        for k,v in records.items():
            z.writestr(k,v)
        z.writestr('manifest.json',encode(metadata))
    print('Metadata only. Keep all original files. Return',path.name)
    print('SHA-256',sha(path.read_bytes()))


if __name__ == '__main__':
    main()
