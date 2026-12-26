# Precision vs. Structure

## Phase 2 · ArxivQA exact retrieval

**CPU pilot passed. Full B0 validation pending.** The first document dataset is
the official [ViDoRe v1 ArxivQA BEIR test split](https://huggingface.co/datasets/vidore/arxivqa_test_subsampled_beir).
The [implementation plan](IMPLEMENTATION_PLAN.md#validation-sequence) explains the sequence and resource estimates.
The current workspace already has the inputs, model weights and packages.

From the project directory in the RTX 2050 laptop terminal, run

```bash
.venv-gpu/bin/python -B -m baseline validate
```

Run one validation at a time. This command rechecks the local Parquet files, encodes 500
pages and 500 queries in FP16, exits the encoder, then scores all 250,000 pairs on
CUDA and CPU in separate processes. Both scorers use the same stored vectors and
FP32 arithmetic. The CPU control reads memory-mapped host shards without GPU transfers.
Rerun the command after interruption. Each committed shard holds up to eight items.
A changed manifest, model configuration or corrupt shard stops reuse. Keep the old
directory for diagnosis and move it aside before deliberately rebuilding.

The comparison in `results/phase2/arxivqa/B0-comparison-*.json` identifies both run
directories. Check `passed`, the GPU name, warnings and measured memory before scaling.
Each directory contains `run.json`, `rankings.json` and `per_query.json`. The encoder
reports and shard indexes live in `artifacts/phase2/arxivqa/full-cuda/`. Encoding
times include preprocessing, transfers and shard writes for items processed on that
invocation. Search times cover one complete pass including input reads, transfers,
scoring and top-ten selection. Reference checks are separate. These are initial
timings with no warm-up or percentile estimates.

### Reproduction and tests

On a fresh checkout, first provision a Phase 1 environment and cache the pinned
document model using the instructions below. Install the single extra reader into
an isolated project directory and fetch the three checksum-pinned files once.
Allow at least 1 GiB free for ArxivQA plus about 154 MiB for PyArrow.

```bash
.venv-gpu/bin/python -B -m pip install --only-binary=:all: --no-deps --target .cache/phase2-deps -r requirements-phase2.txt
.venv-gpu/bin/python -B -m baseline prepare --download
.venv-gpu/bin/python -B -m baseline validate --pilot
.venv-gpu/bin/python -B -m unittest discover -s tests -v
```

Only `prepare --download` requests dataset files. For other commands the data and
model must already be local. The pilot also runs with `.venv-cpu/bin/python`.
It uses FP32 and a fixed 12-page, 12-query prefix in `pilot-cpu/` to test restart,
ranking and metrics. It cannot supply full-split B0 results. Tests that use the
real split or pilot skip when those local files are missing.

### Scoring decisions

- Keep the source's corpus IDs, query IDs and graded judgments. Use explicit
  relevance pairs even where IDs happen to match. The full run never filters
  candidates by relevance. ArxivQA supplies rendered images, so no PDF conversion
  is needed for this benchmark.
- Keep every row selected by the model's final scoring mask. Disk shards contain
  variable-length matrices and offsets. Cache only the short query set and stream
  eight pages at a time. For each query row, take the maximum across tiles of
  256 page rows, masking padding with negative infinity. Then sum across query rows.
- Break score ties by ascending numeric corpus ID. Retain ten hits per query,
  sufficient for linear-gain nDCG@5, Recall@1/5 and MRR@10. Average over all queries.
  Each scorer independently checks the first three full-split queries against every
  page with unpadded FP64 MaxSim. The pilot checks every query. The comparison
  requires identical ordered top tens, identical metrics and absolute score differences
  at most 0.0001. Inspect any discrepancy before scaling.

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
