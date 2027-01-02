# Precision vs. Structure

## Phase 7A.1 · Cross-hardware validation

The RTX 2050 ran all 124 jobs on AC. Copy the [transfer ZIP](transfer/Phase7A1.zip) and [SHA-256 file](transfer/Phase7A1.sha256) to each Windows laptop. See the [Windows and Linux instructions](hardware/README.md), the [protocol and RTX 2050 validation record](PHASE7A1_RESULTS.md) and the [implementation plan](IMPLEMENTATION_PLAN.md#phase-7a1--cross-hardware-experimental-validation). Private transfer packages and result ZIPs stay under `transfer/`. Manuscript work is on hold.

## Phase 7A · Literature review

[Research gap and experiment recommendations](PHASE7A_REVIEW.md) · [Searchable review](phase7a/review.html) · [Printable review](output/pdf/Phase7A.pdf) · [51-source matrix](phase7a/matrix.csv) · [Comparison table](phase7a/comparison.csv)

The review was approved. Open the HTML locally to filter studies by subject or search their text. Run `python3 phase7a/build.py` to refresh the HTML from the assessment and CSV files using Python 3.10 or later.

## Phase 6 · Folio

**Local semantic search is ready for review.** From the project root run

```bash
.venv-app/bin/python -B -m folio
```

Open [Folio](http://127.0.0.1:8501) and select **Load samples** or **Add files**.
The existing app environment uses the pinned GPU stack and cached models.
See [installation, usage and testing](folio/README.md), [RTX acceptance results](PHASE6_RESULTS.md)
and the [implementation plan](IMPLEMENTATION_PLAN.md#phase-6-review-gate).

## Phase 5

**Analysis complete and ready for review.** The [findings](PHASE5_RESULTS.md) cover retrieval quality,
storage, peak memory, latency, live indexing and the budget selector. The additional Economics Reports
evaluation used 452 pages and 58 queries. See the [comparison tables](phase5_results/tables.pdf),
[figures](phase5_results/figures/), [data](phase5_results/) and [reproduction guide](analysis5/README.md).
Phase 5 was approved.

## Phase 4

**E1–E5 complete on the RTX 2050.** See the [measurements and limits](PHASE4_RESULTS.md),
[CSV files and figures](phase4_results/), [reproduction guide](experiments/README.md)
and [implementation plan](IMPLEMENTATION_PLAN.md#phase-4-milestones).
Raw event logs and the failed pilot remain under `results/phase4/`.

## Phase 3

**Compression and incremental indexing passed.** Review the [results and limitations](PHASE3_RESULTS.md),
[46-row storage table](PHASE3_STORAGE.csv) and [implementation milestones](IMPLEMENTATION_PLAN.md#milestones).
No new packages or downloads are required in this workspace.

### Check existing indexes

The Phase 2 artifacts and comparison reports must remain available. From the project root, run

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 .venv-cpu/bin/python -B -m unittest discover -s tests -v
.venv-gpu/bin/python -B -m compression recheck 1798286370415812874 --device cuda
```

Use `--device cpu` for a CPU replay. The example run ID belongs to this laptop.
Each replay writes a new JSON report and checks the two fixed queries per candidate
store against the original compressed rankings. To query a saved index directly
with the first ArxivQA query, use the existing CPU environment from the project root.

```python
from baseline.data import BASE, ROOT
from baseline.encode import stores
from compression.index import Index
from compression.retrieve import search

_, _, queries, _ = stores(BASE / "arxivqa", False, "cuda")
query_id, matrix = next(queries.read())
index = Index(ROOT / "artifacts/phase3/1798286370415812874/arxivqa/pages/int8")
view = index.snapshot()
print(view.version, query_id, search(view, matrix, device="cpu"))
```

Here `"cuda"` identifies the original FP16 encoder store. Reading it works on CPU.
Use `flickr30k/pages` for image candidates and `flickr30k/queries` for caption candidates.

### Reproduce Phase 3

Start with completed Phase 2 runs below. Allow 2 GiB free disk for each new build.
Run one command at a time, with GPU access for the live insertion tests.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 .venv-cpu/bin/python -B -m compression build
.venv-gpu/bin/python -B -m compression insert-check --track document
.venv-gpu/bin/python -B -m compression insert-check --track image
```

The build prints a new `results/phase3/storage-<run>.json` path and writes its CSV
alongside it. Use that run number for `recheck`. Indexes live in
`artifacts/phase3/<run>/<dataset>/<pages-or-queries>/<method>/`. Each new run
has its own directory. Saved-evidence tests skip when their inputs are absent.

For custom insertions, create a **separate** writable index using
`Index.create(new_path, index.codec, index.track, index.config["source"])`.
Supply an unused directory and retain the original measured indexes for comparison.
Use `append([(numeric_id_string, fp16_matrix)])` for precomputed rows or
`LiveEncoder(track).insert(writable_index, numeric_id_string, value)` from
[compression.ingest](compression/ingest.py) with a PIL page, photo or gallery caption.
The live encoder uses cached CUDA weights. IDs are canonical nonnegative decimal
strings of at most 128 digits. A commit holds up to eight pages or 64 pooled items.
Take a fresh snapshot after insertion to see new items. Older snapshots stay fixed.

## Phase 2 · Exact retrieval

**Validated on the RTX 2050 and CPU.** See the [measured results](PHASE2_RESULTS.md)
and [implementation plan](IMPLEMENTATION_PLAN.md#validation-sequence).
The laptop already has the models, datasets, Python environments and stored vectors.

### Repeat the validation offline

From this directory, run one split at a time. A successful comparison prints
`"passed": true`. Check ArxivQA first. Stop on any mismatch.

```bash
.venv-gpu/bin/python -B -m baseline --dataset arxivqa validate
.venv-gpu/bin/python -B -m baseline --dataset infovqa validate
.venv-gpu/bin/python -B -m baseline --dataset docvqa validate
.venv-gpu/bin/python -B -m baseline --dataset flickr30k validate
```

Each command verifies local source hashes, regenerates the manifests and resumes
the FP16 CUDA encoder if needed. The encoder exits before separate CUDA and CPU
scorers read the same vectors and compute FP32 scores. The CPU control never
transfers vectors to the GPU. The two tracks have separate indexes.

- Rerun the same command after interruption. Each committed shard holds up to
  eight document items or 64 Flickr30k items. An incompatible manifest, model
  configuration or corrupt shard stops reuse. Preserve the old directory before
  deliberately rebuilding. With complete shards, validation only repeats scoring.
- In `artifacts/phase2/<dataset>/`, find the source files, dataset metadata,
  corpus, queries and relevance judgments. In `full-cuda/`, find the encoder
  reports and `pages/` and `queries/` stores. For Flickr30k these hold images and captions.
- In `results/phase2/<dataset>/`, each `B0-comparison-*.json` identifies both run
  directories. Each has `run.json`, `rankings.json` and `per_query.json`. Flickr30k
  also has `reverse_rankings.json` and `per_image.json`. New runs preserve prior reports.

### Fresh checkout and tests

First provision the Phase 1 GPU environment and cache both pinned models as below.
Install the Parquet reader into its own project directory. Check `df -h .`,
`free -h` and `nvidia-smi` before downloading. Budget 1 GiB free disk per split
plus 154 MiB for PyArrow, 4 GiB available host RAM and 2 GiB free VRAM for
sequential runs. See the [preflight estimates](IMPLEMENTATION_PLAN.md#initial-resource-estimate-before-dataset-download).

```bash
.venv-gpu/bin/python -B -m pip install --only-binary=:all: --no-deps --target .cache/phase2-deps -r requirements-phase2.txt
.venv-gpu/bin/python -B -m baseline --dataset arxivqa prepare --download
.venv-gpu/bin/python -B -m baseline --dataset arxivqa validate --pilot
.venv-gpu/bin/python -B -m baseline --dataset arxivqa validate
```

After ArxivQA passes, repeat `prepare --download` and `validate` in order for each
remaining split, replacing `arxivqa` with its dataset name. Only `prepare --download`
fetches dataset files. The optional CPU pilot is specific to ArxivQA and uses a
fixed 12-page, 12-query prefix in `pilot-cpu/`. It compares two block sizes in FP32.

```bash
OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 .venv-gpu/bin/python -B -m unittest discover -s tests -v
```

Tests also run with `.venv-cpu/bin/python`. They use CPU arithmetic and saved
evidence. Tests for absent datasets, pilot outputs or paired runs skip until those
files exist. All 33 tests ran on this workspace without skips in both environments.

### Scoring decisions

- Keep every candidate, original query ID and relevance judgment. ViDoRe supplies
  rendered pages, so this benchmark requires no local PDF rendering.
- Store only rows selected by ColModernVBERT’s final scoring mask. Keep the short
  query matrices in memory and stream eight pages at a time. Compute maxima over
  256-row tiles, mask padding with negative infinity and sum over valid query rows.
- Store one pooled SigLIP vector per image or caption. Normalize in FP32 and
  score 64 queries at a time against the current gallery. Check both directions.
- Break ties by ascending numeric candidate ID. Compare ordered top tens and
  aggregate metrics exactly. Maximum absolute score tolerances are 0.0001 for
  MaxSim and 0.00001 for cosine. Independent FP64 checks cover every candidate
  for the first three queries per direction and every pilot pair. The test suite
  additionally checks both full Flickr30k rankings against NumPy FP64.

## Phase 1 · Local encoder feasibility

**Phase 1 passed on the RTX 2050 on 26 December 2026.** Both laptop-terminal
runs used FP16 inference in separate processes with Python 3.12.3, PyTorch
2.9.1+cu126 and NVIDIA driver 620.85.02. CUDA reported 3,792.6 MiB of VRAM.
The Pop!_OS 24.04 laptop has an i5-11320H and 7.5 GiB RAM.

See the [PRD](PRD.md) for the requirements and the [implementation plan](IMPLEMENTATION_PLAN.md#current-progress) for progress. Raw JSON reports stay in the local `results/` directory because they can contain machine-specific paths.

| Encoder | Item encoding | Query encoding | Scoring | Peak allocated / reserved | Largest NVML process snapshot | Peak host RSS |
|---|---:|---:|---:|---:|---:|---:|
| ColModernVBERT | 867.11 ms timetable, 831.43 ms recipe | 11.70 ms | 0.122 ms | 962.7 / 1,064 MiB | 1,164 MiB | 2,338 MiB |
| SigLIP | 11.73 ms | 5.75 ms for two captions | 0.280 ms | 415.2 / 434 MiB | 534 MiB | 2,056 MiB |

All valid vectors were finite and nonzero. Each page produced 1,149 × 128 values
(294,144 bytes) and the query produced 21 × 128 (5,376 bytes). MaxSim matched
the reference exactly for both pages, ranking the timetable above the recipe
(14.6190 vs 5.1037). SigLIP produced one 768-dimensional vector per image or
caption (1,536 bytes each). The astronaut caption beat the fruit caption
(0.11938 vs −0.02965). The largest absolute difference from the reference was
below 0.000042. These are single samples for the fixtures only.

## CPU checks

Both offline FP32 CPU runs passed with four PyTorch threads. Six unit tests and
`pip check` passed. These single samples include other host activity.

| Report in `results/` | Item encoding | Query encoding | Scoring | Peak host RSS | Match / distractor |
|---|---:|---:|---:|---:|---:|
| `document-offline-cpu.json` | 16,506 ms timetable, 18,488 ms recipe | 72.03 ms | 0.104 ms | 2,107 MiB | 14.6265 / 5.1053 |
| `image-offline-cpu.json` | 152.31 ms | 91.99 ms for two captions | 0.031 ms | 1,109 MiB | 0.11935 / −0.02966 |

## Run on the laptop

The existing `.venv-gpu` has PyTorch 2.9.1+cu126 and passed `pip check`, six unit tests,
and both offline import and cache checks. Earlier sandbox attempts detected zero
CUDA devices. The successful runs above came from the laptop terminal.
To repeat offline without overwriting the original GPU reports, run

```bash
nvidia-smi
HF_HUB_OFFLINE=1 .venv-gpu/bin/python scripts/probe_document.py --device cuda --output results/document-repeat.json
HF_HUB_OFFLINE=1 .venv-gpu/bin/python scripts/probe_image.py --device cuda --output results/image-repeat.json
```

### Fresh environment only

Use a normal Linux terminal in this directory. Confirm `nvidia-smi` lists the RTX 2050
before proceeding. The [PyTorch 2.9.1 wheel pair](https://pytorch.org/get-started/previous-versions/#v291)
uses the CUDA 12.6 runtime inside the virtual environment.
[NVIDIA documents backward compatibility](https://docs.nvidia.com/deploy/cuda-compatibility/latest/minor-version-compatibility.html)
for newer drivers. The pinned models use safetensors and the project-local
`.cache/huggingface` by default. A first run without that cache needs network access.

```bash
nvidia-smi
python3.12 -m venv .venv-gpu
source .venv-gpu/bin/activate
python -m pip install --index-url https://download.pytorch.org/whl/cu126 torch==2.9.1+cu126 torchvision==0.24.1+cu126
python -m pip install -r requirements.txt
python -m pip check
python -m unittest discover -s tests -v
python scripts/probe_document.py --device cuda
python scripts/probe_image.py --device cuda
```

Run sequentially. Each command exits before the next model loads. Inspect
`results/probe_document-cuda.json` and `results/probe_image-cuda.json`.
Both must identify the RTX 2050, report `status: passed` and `gpu_validated: true`.
Missing NVML data means incomplete validation. Failures return nonzero.
Use `--output PATH` to preserve additional runs. Set `HF_HUB_OFFLINE=1` for cached runs.
For CPU checks use a separate environment, replacing `cu126` with `cpu` in the wheel command
and passing `--device cpu` to each probe. The existing `.venv-cpu` is ready for those checks.

## What the probes measure

- [ColModernVBERT merged](https://huggingface.co/ModernVBERT/colmodernvbert-merged)
  uses the card's Sentence Transformers API. Each generated page and query is encoded
  separately. The final scoring mask selects rows before MaxSim. Both scores must match
  `model.similarity` and the timetable must beat the cake recipe. The backbone loader reports
  two unused `custom_text_proj` tensors. Both matched the checkpoint's separate `1_Dense`
  projection exactly in local inspection.
- [SigLIP Base/16](https://huggingface.co/google/siglip-base-patch16-224) uses one
  [public-domain NASA photo](https://scikit-image.org/docs/stable/api/skimage.data.html#skimage.data.astronaut)
  and two captions padded to 64 positions. The processor supplies no attention mask.
  Transformers warns about default BOS/EOS IDs in the model config. The probe checks
  the actual token IDs and compares cosine scores with the model's logits after undoing
  scale and bias. The astronaut caption must beat the fruit caption.
- Inference uses FP16 on CUDA or FP32 on CPU. Scoring uses FP32. Each encoding and
  score gets one warm-up and one wall-clock sample including preprocessing and transfer
  for encodings. CUDA synchronizes before and after timing. Load excludes downloads.
  Reference checks are separate. Embedding bytes count tensor payload only. CUDA peaks
  include resident allocations and cached reserves. NVML process/device usage and host
  RSS are snapshots. Peak RSS covers the process lifetime. JSON includes package versions,
  model revisions, warnings and measurements. These tiny checks establish feasibility only.
