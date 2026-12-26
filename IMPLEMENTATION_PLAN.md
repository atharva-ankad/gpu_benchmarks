# Implementation Plan — Precision vs. Structure

**Companion** [Product and research requirements](PRD.md)  
**Last updated** 26 December 2026

## Current progress

- [x] Research direction, preliminary literature review and supervisor briefing.
- [x] Phase 1 — Hardware and model feasibility on the RTX 2050 (F1).
- [ ] Phase 2 — Uncompressed retrieval baseline.
- [ ] Phase 3 — Compression and incremental index.
- [ ] Phase 4 — Experiments E1–E5.
- [ ] Phase 5 — Analysis.
- [ ] Phase 6 — Working application.
- [ ] Phase 7 — Manuscript and artifact.

Phase 2 is in progress. The project owner manages Git and GitHub. Phase 3 requires a validated Phase 2 and explicit owner approval.

## Phase 1 — Validate models and hardware

**Gate passed on 26 December 2026.** Both laptop runs reported `status: passed` and `gpu_validated: true` on the NVIDIA GeForce RTX 2050.

- [x] Inspected Python, the GPU driver, CUDA compatibility, RAM and disk. Created isolated CPU and GPU environments using [pinned dependencies](requirements.txt). The system driver and toolkit were unchanged.
- [x] Ran the [ColModernVBERT probe](scripts/probe_document.py) first. Masked MaxSim matched the reference exactly and ranked the timetable above the recipe (14.6190 vs 5.1037).
- [x] Ran the [SigLIP probe](scripts/probe_image.py) in a separate process. The astronaut caption beat the fruit caption (0.11938 vs −0.02965). The maximum absolute difference from the reference was below 0.000042.
- [x] Checked vector counts, dimensions, finite values and payload bytes. Recorded synchronized timings, CUDA allocator peaks, NVML snapshots, host RAM and package versions in each JSON report.
- [x] Verified both offline CPU runs, six [unit tests](tests/test_probes.py) and `pip check`.

The [feasibility report](README.md) summarizes the measurements and reproduction commands. The successful laptop reports are local files `results/probe_document-cuda.json` and `results/probe_image-cuda.json`. Earlier sandbox attempts stopped before inference because the GPU was inaccessible there. The sample runs establish feasibility only.

## Phase 2 — Build the uncompressed retrieval baseline

**Objective:** Establish valid, reproducible retrieval before experimenting with compression.

### Validation sequence

- [x] **2A — Freeze inputs and budget.** Pinned the official ViDoRe v1 ArxivQA BEIR test split. All three SHA-256 checks passed. Found 500 unique page IDs, 500 unique query IDs and 500 judgments, with no duplicate image bytes, repeated query texts or unjudged pages.
- [x] **2B — Encode and resume.** The document encoder streamed one page at a time and stored valid vectors in uncompressed NumPy shards. Tests covered interruption, restart, incompatible IDs, invalid rows and corrupt payloads.
- [x] **2C — Retrieve and evaluate.** Tested exact blocked MaxSim against an independent exhaustive scorer, including masks, negative scores, ties and multiple positives. The pilot saved rankings, per-query metrics, timings and memory.
- [ ] **2D — Validate ArxivQA.** The CPU pilot passed. The full FP16 run is underway on the host RTX 2050. The first 120 pages passed checksum, dimension and vector checks. Verify the [reports and acceptance checks](README.md#scoring-decisions) before proceeding.
- [ ] **2E — Extend document coverage.** After 2D, budget and validate InfoVQA and DocVQA separately, retaining all negatives and official relevance judgments.
- [ ] **2F — Validate the image track.** Use a separate SigLIP index and documented Flickr30k test split. Check normalized scores, caption mappings and CPU control. Review both tracks before closing Phase 2.

### Initial resource estimate (before dataset download)

[ArxivQA test](https://huggingface.co/datasets/vidore/arxivqa_test_subsampled_beir/tree/4abc1ddbb7247b6bb1447227923c0b9ebef5dd49) has 500 pages, 500 queries and 500 judgments. The three Parquet files total 77,202,741 bytes (73.6 MiB). At the Phase 1 sample lengths, 500 × (1,149 + 21) × 128 × 2 bytes gives 142.8 MiB of FP16 payload. Allow 1 GiB free for input, variable lengths, manifests, checkpoints and rankings, excluding the existing model cache. The host showed 22 GiB free disk and 3.1 GiB available RAM. Plan for roughly 3 GiB host RAM and 1.5–2 GiB VRAM with one image at a time, based on the Phase 1 peaks of 2,338 MiB RSS and 1,164 MiB NVML process usage. These are estimates. Measure actual sizes and peaks before scaling.

### ArxivQA pilot evidence

The CPU FP32 integration run used the first 12 corpus rows and first 12 numeric query IDs independently. All judgments for those queries were present. It evaluated 144 pairs. The two block configurations (8 pages × 256 tokens and 3 × 127) produced identical top tens and scores. The largest difference from the unpadded FP64 reference was 0.00000506 or less. Encoding took 182.64 s for pages and 1.11 s for queries, with peak process RSS of 2,211 MiB. The FP32 payload contained 10,874 page vectors and 419 query vectors. This reduced candidate pool serves only as an integration test. No full-split quality or CUDA performance claim follows from it.

All 22 tests passed under both Python environments on CPU, including all 144 pilot scores against an independent FP64 reference and a separate scikit-learn check of nDCG@5. A second validation reused the shard files byte for byte. The initial sandbox CUDA attempt failed before inference. The host retry started with 22 GiB free disk, 3.6 GiB available RAM and 3,793 MiB free GPU memory.

### Deliverable checklist

1. Select ViDoRe v1 subsets; create corpus and query/qrels manifests from official splits. Inspect duplicates and image/page IDs.
2. Implement disk-backed streaming document embedding with checkpoints.
3. Implement exact blockwise MaxSim; test against a brute-force small reference, including padded/masked vectors.
4. Calculate official-compatible retrieval metrics and save B0 results per dataset.
5. Repeat the same approach for Flickr30k, using standard test ground truth and a separate image index.
6. Implement CPU-resident scoring control, recording its actual scoring precision.

**Deliverables:** valid manifests, canonical embeddings, ranking files, B0 quality and initial latency/memory results, tests.  
**Gate:** baseline retrieval is correct, evaluated against proper relevance labels, and does not load every dataset into RAM simultaneously.

## Phase 3 — Compression and incremental index

**Objective:** Create memory-saving stored representations that can actually be searched.

1. Implement FP16 baseline, symmetric INT8 with scales and packed sign binary format, including bounded dequantization/reconstruction.
2. Implement seeded random pruning and one stronger query-agnostic selection method.
3. Implement simple pooling and similarity-based merging on the document track.
4. Produce compression variants from the same canonical stored embeddings; measure payload plus overhead. Match memory budgets wherever possible.
5. Implement append-only/chunked insertions with committed versioning and stable IDs.
6. Test correctness, degenerate inputs, quantization packing/unpacking, ordering, ties, padding, and concurrent reads/inserts.

**Deliverables:** compressor and index adapters, format metadata, unit tests, actual compression-ratio table.  
**Gate:** every supported variant returns ranked results and a new indexed item becomes searchable; no full-index decompression or avoidable full-index copies.

## Phase 4 — Main research experiments

**Objective:** Generate reliable data for the paper using the PRD's controls.

| Experiment | Procedure | Output |
|---|---|---|
| E1 | Evaluate all variants on the same retrieval tasks | Accuracy and relative loss table |
| E2 | Increase real corpus size; test allocation budgets | Storage, VRAM/RAM, maximum stable corpus |
| E3 | Warm up and repeat fixed query workloads | P50/P95/P99, component latency and CPU comparison |
| E4 | Add a known sequence of actual new files | Compression cost, indexing throughput, peak memory |
| E5 | Run search requests and incremental ingestion concurrently | Tail latency, throughput, backlog, failures and memory |

Start with a small E5 proof of concept before full E1–E4 runs, so index concurrency is not discovered to be broken at the end. Then execute the full experiment matrix. Avoid expanding every parameter combination; choose a small core set and expand after pilot measurements.

**Deliverables:** configuration files, raw JSONL/CSV, run metadata, failure logs and reproducible plotting scripts.  
**Gate:** every reported number traces to an actual run with matched settings; repeatability and negative outcomes are documented; no invented accuracy or speed claims.

## Phase 5 — Analyze and refine the contribution

1. Plot retrieval quality vs. measured memory and vs. P95 latency. Identify Pareto-efficient configurations.
2. Compare relative degradation when ingestion runs; examine which methods fail or lose throughput at each workload.
3. Explain observed trade-offs (compression cost, token count, dequantization, scoring and memory contention) only when supported by instrumentation.
4. Validate conclusions on at least one additional benchmark subset or device if feasible. Keep hardware-specific findings clearly qualified.
5. If experiments warrant it, implement a simple benchmark-derived memory-budget selector; validate on held-out workloads. Do not treat it as a mandatory new algorithm.

**Deliverables:** final tables, graphs, limitations, revised research contribution.  
**Gate:** conclusions are evidence-based, including unexpected and negative results.

## Phase 6 — Working local application

1. Expose ingestion for PDFs and images, with local paths and page/thumbnail previews.
2. Connect search to the tested retrieval core and provide separate document and image results.
3. Allow selection of prepared compression variants and display actual memory/latency metrics.
4. Verify new-file searchability, offline operation after setup, and graceful handling of an exhausted memory budget.

**Deliverable:** small Gradio or Streamlit demo using the benchmarked code; no separate rewrite.  
**Gate:** the demo is functional on the target hardware and clearly distinguishes measured metrics from estimates.

## Phase 7 — Manuscript and artifact

Begin the introduction, methods, and related work during Phases 1–3 instead of waiting for all results. Finalize only after Phase 5.

- Update the literature matrix around compression, efficient late interaction, local-first retrieval and streaming indexes.
- Verify claims in original sources; distinguish peer-reviewed papers from preprints.
- Present research question, methodology, E1–E5, statistical/measurement controls, results and limitations.
- Publish a reproducible artifact or provide a clean archive; include dependencies, configuration, data/model revisions and scripts.
- Confirm acceptable publication evidence with faculty and choose a legitimate venue with verified Scopus coverage. No parallel submissions to different venues.

**Gate:** supervisor-reviewed, submission-ready manuscript and artifact. Publication and indexing depend on the external venue.

---

## Recommended repository structure

Keep it small initially; create modules only when a phase requires them.

```text
precision-vs-structure/
├── PRD.md
├── IMPLEMENTATION_PLAN.md
├── README.md
├── pyproject.toml or requirements lock
├── .gitignore
├── configs/
│   ├── models/
│   └── experiments/
├── src/
│   ├── encoders/
│   ├── data/
│   ├── compression/
│   ├── retrieval/
│   ├── indexing/
│   └── monitoring/
├── scripts/
│   ├── probe_document.py
│   └── probe_image.py
├── benchmarks/
│   ├── runner.py
│   ├── accuracy.py
│   ├── scalability.py
│   ├── latency.py
│   ├── ingestion.py
│   └── concurrency.py
├── tests/
├── artifacts/            # local manifests, embedding shards; ignored in Git
├── results/              # raw runs, plots, environment metadata
├── app/                  # created only after the research pipeline works
└── paper/                # bibliography, outline, manuscript
```

Exclude model caches, dataset downloads, private files, environment files and generated embedding indices from Git. Record artifact hashes or manifests instead.

---

## Phase 1 reference

Use the [tested setup and run commands](README.md#run-on-the-laptop) to repeat the probes. Use a distinct `--output` path to preserve the original results.

<details>
<summary>Original setup notes and task prompt (archived)</summary>

Run these on the **actual laptop**, not in a remote coding sandbox.

```bash
mkdir -p ~/projects/precision-vs-structure
cd ~/projects/precision-vs-structure
git init

python3 --version
nvidia-smi
free -h
df -h .
```

If PyTorch is already available in an existing virtual environment, activate it and inspect its CUDA configuration:

```bash
python -c "import torch; print('PyTorch:', torch.__version__); print('CUDA build:', torch.version.cuda); print('CUDA available:', torch.cuda.is_available()); print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'None')"
```

Do not install incompatible libraries blindly. First inspect the output and choose the official supported model/Transformers/PyTorch versions. Use project-local dependencies after the existing setup has been inspected.

### Phase 1 probe output contract

Every probe should write JSON plus human-readable console output. Record:

- Device, model ID and model revision, package versions, inference dtype.
- Item and query shapes; number of *valid* tokens; dimension.
- Embedding bytes, model memory after load, and peak memory during each operation.
- Warm-up count; synchronized encoding and scoring durations.
- Small reference ranking/score; finite-value and shape checks.
- Any errors, warnings, fallback path and measurement limitations.

### Prompt for your coding agent

Copy both project documents into the repo, then give the coding agent:

> Read PRD.md and IMPLEMENTATION_PLAN.md in full. Work on Phase 1 only. Inspect the local hardware and installed Python/CUDA environment; do not automatically upgrade CUDA or install arbitrary dependencies. Use the official model cards/documentation to select a compatible pinned environment. First create a small, independently runnable ColModernVBERT feasibility probe that encodes a sample page and query, checks shapes and valid vectors, performs a small MaxSim sanity test, and writes real synchronized latency and memory measurements to JSON. Add only the minimum setup documentation, fixtures/tests and dependencies required to run the probe. Then implement the equivalent SigLIP probe separately; do not load both models together. Never fabricate output or mark GPU validation complete if the current machine has no CUDA GPU. Run tests the available environment actually supports, and report remaining commands I must run on the RTX 2050. Stop after Phase 1; do not implement compression, full datasets, a vector database or UI yet.

</details>
