# Implementation Plan — Precision vs. Structure

**Companion** [Product and research requirements](PRD.md)  
**Last updated** 2 January 2027

## Current progress

- [x] Research direction, preliminary literature review and supervisor briefing.
- [x] Phase 1 — Hardware and model feasibility on the RTX 2050 (F1).
- [x] Phase 2 — Uncompressed retrieval baseline.
- [x] Phase 3 — Compression and incremental index.
- [x] Phase 4 — Experiments E1–E5.
- [x] Phase 5 — Analysis and additional benchmark validation.
- [x] Phase 6 — Working application.
- [x] Phase 7A — Literature review and research gap assessment, approved.
- [x] Phase 7A.1 — [Combined analysis ready for review](cross_hardware/ANALYSIS.md). RTX 2050 and 3050 passed strictly. RTX 4050 remains secondary.
- [ ] Phase 7B — Manuscript and artifact, pending approval.

Phase 2 passed on 26 December 2026. See the [measured results](PHASE2_RESULTS.md) and [reproduction commands](README.md#repeat-the-validation-offline). Phase 3 passed on 26 December 2026. See the [compression results](PHASE3_RESULTS.md) and [storage measurements](PHASE3_STORAGE.csv). Phase 4 passed on 26 December 2026. Review the [measurements](PHASE4_RESULTS.md) and [reproduction guide](experiments/README.md). Phase 5 was [approved](PHASE5_RESULTS.md). Phase 6 passed [validation](PHASE6_RESULTS.md). [Phase 7A](PHASE7A_REVIEW.md) was approved. Phase 7A.1 precedes the manuscript. Drafting requires separate owner approval. The project owner manages Git and GitHub.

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
- [x] **2D — Validate ArxivQA.** All 500 queries searched all 500 pages. The GPU and CPU returned identical ordered top tens and metrics. Maximum shared-hit score difference was 0.00000382 or less. The independent report checks and all 23 tests passed.
- [x] **2E — Extend document coverage.** Validated InfoVQA and DocVQA separately after ArxivQA, retaining all negatives and official relevance judgments.
- [x] **2F — Validate the image track.** Verified both directions on the Flickr30k Karpathy test split with a separate SigLIP index, a CPU control and an exhaustive NumPy FP64 ranking check.

### Initial resource estimate (before dataset download)

[ArxivQA test](https://huggingface.co/datasets/vidore/arxivqa_test_subsampled_beir/tree/4abc1ddbb7247b6bb1447227923c0b9ebef5dd49) has 500 pages, 500 queries and 500 judgments. The three Parquet files total 77,202,741 bytes (73.6 MiB). At the Phase 1 sample lengths, 500 × (1,149 + 21) × 128 × 2 bytes gives 142.8 MiB of FP16 payload. Allow 1 GiB free for input, variable lengths, manifests, checkpoints and rankings, excluding the existing model cache. The host showed 22 GiB free disk and 3.1 GiB available RAM. Plan for roughly 3 GiB host RAM and 1.5–2 GiB VRAM with one image at a time, based on the Phase 1 peaks of 2,338 MiB RSS and 1,164 MiB NVML process usage. These are estimates. Measure actual sizes and peaks before scaling.

### Full document runs

ArxivQA used 112.45 MiB for the two FP16 stores including indexes. Peak host RSS was 2,377 MiB and peak CUDA reservation was 1,252 MiB. Search took 9.004 s on CUDA and 18.111 s on CPU. nDCG@5 was 0.749656, Recall@1 was 0.668, Recall@5 was 0.826 and MRR@10 was 0.730316. The paired report is `results/phase2/arxivqa/B0-comparison-1798273175142534934.json`.

**2E budget before download.** The pinned InfoVQA and DocVQA Parquet files total approximately 168.1 and 278.8 MiB respectively. Allow 1 GiB disk per split for source, variable-length vectors, manifests and results. Based on ArxivQA, budget 3 GiB host RAM and 2 GiB VRAM for one encoder at a time. Before InfoVQA, the host showed 22 GiB free disk, 3.9 GiB available RAM and 3,793 MiB free VRAM.

The DocVQA download began with 22 GiB free disk, 3.0 GiB available RAM and 2,481 MiB free GPU memory during InfoVQA. Both datasets passed SHA-256 checks and a direct comparison of every manifest judgment with the original Parquet rows. InfoVQA has 494 queries including three with multiple relevant pages. DocVQA has 451 including 22 with multiple relevant pages. Both use all 500 pages. Each model run is isolated. Input preparation can overlap with encoding of a different split, so the initial timings include possible background I/O.

InfoVQA passed on all 247,000 pairs with identical CPU and CUDA top tens and nDCG@5 of 0.865673. The largest shared-hit score difference was below 0.000004. The two stores used 91.45 MiB. Peak RSS reached 3,166 MiB, slightly over the estimate. Allow 4 GiB available host memory for future document runs. DocVQA started with 4.5 GiB available RAM, 21 GiB free disk and 3,793 MiB free VRAM. The test suite passed 25 checks with only the pending DocVQA evidence check skipped.

DocVQA passed on 225,500 pairs with identical top tens and nDCG@5 of 0.560399. The two stores used 133.07 MiB, peak RSS was 2,669 MiB and the peak CUDA reservation was 1,252 MiB. All three document result sets passed independent verification. The suite passed 31 checks with only the pending Flickr30k run skipped.

### Full image run

**2F budget before download.** The Flickr30k Karpathy test Parquet and independent annotation CSV require about 147.2 MiB. The FP16 payload for 1,000 images and 5,000 captions is 8.79 MiB (6,000 × 768 × 2 bytes). Allow 1 GiB free disk for sources and outputs, 2.5 GiB host RAM and 1 GiB VRAM for batch-one SigLIP, based on Phase 1. The preflight showed 22 GiB free disk, 2.9 GiB available host RAM and 2,481 MiB free GPU memory. Only test images were downloaded. All 1,000 filenames and 5,000 captions matched the separate test annotations in order within each image. The document encoder exited before SigLIP loaded.

Before SigLIP, the host showed 21 GiB free disk, 4.1 GiB available RAM and 3,793 MiB free VRAM. The tokenizer audit flagged caption 118950 (90 tokens). The encoder uses explicit truncation to 64 positions and checks every actual input for valid IDs and terminal EOS.

The two Flickr30k stores used 8.96 MiB. Peak RSS was 2,013 MiB and the CUDA reservation peaked at 434 MiB. Caption-to-image Recall@1 was 0.7468 and image-to-caption Recall@1 was 0.8910. The cosine rankings matched across CUDA, CPU and independent FP64 calculations for all 6,000 queries.

### ArxivQA pilot evidence

The CPU FP32 integration run used the first 12 corpus rows and first 12 numeric query IDs independently. All judgments for those queries were present. It evaluated 144 pairs. The two block configurations (8 pages × 256 tokens and 3 × 127) produced identical top tens and scores. The largest difference from the unpadded FP64 reference was 0.00000506 or less. Encoding took 182.64 s for pages and 1.11 s for queries, with peak process RSS of 2,211 MiB. The FP32 payload contained 10,874 page vectors and 419 query vectors. This reduced candidate pool serves only as an integration test. No full-split quality or CUDA performance claim follows from it.

All 22 tests passed under both Python environments on CPU, including all 144 pilot scores against an independent FP64 reference and a separate scikit-learn check of nDCG@5. A second validation reused the shard files byte for byte. The initial sandbox CUDA attempt failed before inference. The host retry started with 22 GiB free disk, 3.6 GiB available RAM and 3,793 MiB free GPU memory.

### Phase 2 validation decision

**Passed.** The [results report](PHASE2_RESULTS.md) links the dataset sources and identifies the local runs. All 33 tests passed in both existing environments without skips. Phase 1 script, requirement, test and result checksums were unchanged.

- [x] Verify pinned test sources, split counts, identifiers, duplicates and relevance mappings.
- [x] Store valid FP16 embeddings on disk with restartable, checksummed shards.
- [x] Verify exact blocked MaxSim with variable lengths, negative scores and masked padding.
- [x] Save all document rankings, per-query metrics and initial timing and memory records.
- [x] Verify separate pooled SigLIP retrieval in both directions.
- [x] Compare CPU and CUDA FP32 scores on identical embeddings for every split. All ordered top tens and aggregate metrics matched.

The document inputs were already rendered. Local PDF ingestion belongs to the application work. Optional ViDoRe v2 validation is deferred. The single-pass timings cover the initial baseline only. Repeated latency experiments remain in Phase 4. Phase 3 uses these saved vectors as its only benchmark input.

## Phase 3 — Compression and incremental index

**Objective:** Create memory-saving stored representations that can actually be searched.

### Milestones

- [x] **3A — Freeze B0.** Verified all eight FP16 stores and saved checksums of 587 Phase 2 files. The host had 21 GiB free disk and 4.3 GiB available RAM. Allow 2 GiB of new disk for all variants. Use bounded CPU builds with one page at a time and separate Phase 3 output paths.
- [x] **3B — Quantization.** Three independent codec tests passed. INT8 uses one FP32 scale per row. Packed little-endian signs reconstruct to unit length. Checked exact bytes, rounding bounds, tail padding, zero rows and nonfinite inputs.
- [x] **3C — Pruning.** Three selection tests passed. Per-ID PCG64 sampling and cosine farthest-first traversal preserve original ordering. All methods retain the ceiling of the target count per page.
- [x] **3D — Pooling and merging.** Three reduction tests passed. Contiguous groups and cosine assignment to spaced anchors use normalized sums, deterministic ties and a representative fallback on cancellation.
- [x] **3E — Incremental search.** Six index tests passed, including competing writers and interrupted publication. The RTX 2050 encoded fresh fixtures in separate document and image processes. The new item ranked first in all 21 three-candidate checks while previous snapshots remained unchanged.
- [x] **3F — Measure and verify.** Built 46 full compressed indexes from the same five candidate stores. Verified candidate IDs, storage accounting, sample rankings and original checksums. See [Phase 3 results](PHASE3_RESULTS.md).

All query vectors stay uncompressed. Flickr30k uses separate image and caption candidate stores for the two directions. Full quality, capacity, latency, ingestion and contention experiments remain in Phase 4.

**Deliverables:** compressor and index adapters, format metadata, unit tests, actual compression-ratio table.  
**Gate:** every supported variant returns ranked results and a new indexed item becomes searchable; no full-index decompression or avoidable full-index copies.

### Phase 3 validation decision

**Passed.** All 92 compressed sample searches matched across CPU and CUDA, with independent FP64 score checks. Tests of all 21 live insertion cases passed. All 53 tests passed in each existing environment, with no skips. Checksums of all 587 preserved Phase 2 files matched.

The document indexes measured 1.939× for INT8 and 15.966–15.977× for packed binary. Structural variants at each retention level differed by at most three bytes. Their measured ratios were 1.998–1.999×, 3.984–3.992× and 7.958–7.972×. The two image-track candidate stores measured 1.976–1.982× for INT8 and 13.294–13.867× for binary. These ratios describe file bytes. Phase 4 reuses the verified indexes.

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

### Phase 4 milestones

- [x] **4A** The first pilot exposed a missing decoder delegation in the timing wrapper. The corrected INT8 pilot passed with 16 initial pages, 10 queries, two live commits and three query service intervals overlapping ingestion. Snapshots progressed from version 2 to 4. The encoder mutex caused up to 755 ms of query wait. Both records were retained.
- [x] **4B** All 51 task and method combinations completed. The blocked scorer reproduced the ordered top tens for all 7,445 B0 queries. The raw results retain per-query metrics and rankings.
- [x] **4C** All 18 isolated memory jobs passed. Each prefix passed streamed search and three resident searches. Under 64 MiB, FP16 held 295 pages, INT8 held 586 and binary held the complete 1,500-page pool. All methods fit the available corpus without an artificial cap.
- [x] **4D** Completed four repetitions of 32 live queries per configuration. All 1,280 paired CPU and CUDA rankings matched. CPU median scoring time was lower on these fixed workloads. INT8 and binary raised median end-to-end latency on Flickr30k.
- [x] **4E** E4 committed all 152 live additions across ten isolated trials. Throughput ranged from 1.42 to 1.45 pages/s and 66.85 to 69.97 photos/s. E5 completed all 16 configurations with 360 queries and 60 live commits. No requests were dropped.
- [x] **4F** Both environments passed 64 tests. Regenerated five CSV tables and ten SVG plots byte for byte. Verified 3,545 prior file hashes and archived both pilots and all successful trials.

### Workload choices after the pilot

E2 uses the real 1,500-page pool in ArxivQA, InfoVQA and DocVQA order plus a separate 1,000-photo gallery. Test payload caps of 8 and 64 MiB for pages and 64 and 512 KiB for photos, separately from total process memory. E3 and E4 compare all precision formats and four 25% structural methods on documents, plus precision formats on images. E3 uses four repeats of 32 seeded requests after three warm-ups. E4 adds eight pages or 32 images to 128 existing items. E5 uses 128 initial pages, 30 queries at 200 ms intervals and five live additions at 1,200 or 350 ms intervals. Compare B0, INT8, binary and 25% similarity merging. These smaller systems workloads are separate from E1 evaluation.

### Phase 4 validation decision

**Passed for the tested workloads.** See the [results and limitations](PHASE4_RESULTS.md) and [selected run IDs](phase4_results/runs.json). The first pilot exposed a wrapper defect, which was corrected before scaling. All 59 full-suite jobs completed. Capacity is bounded by the available real data and the stated payload budgets. E5 high-rate P95 response times were 2.02–2.30 seconds with one shared encoder. No sustained-rate or physical OOM threshold was established. The owner subsequently approved analysis.

## Phase 5 — Analyze and refine the contribution

1. Plot retrieval quality vs. measured memory and vs. P95 latency. Identify Pareto-efficient configurations.
2. Compare relative degradation when ingestion runs; examine which methods fail or lose throughput at each workload.
3. Explain observed trade-offs (compression cost, token count, dequantization, scoring and memory contention) only when supported by instrumentation.
4. Validate conclusions on at least one additional benchmark subset or device if feasible. Keep hardware-specific findings clearly qualified.
5. If experiments warrant it, implement a simple benchmark-derived memory-budget selector; validate on held-out workloads. Do not treat it as a mandatory new algorithm.

**Deliverables:** final tables, graphs, limitations, revised research contribution.  
**Gate:** conclusions are evidence-based, including unexpected and negative results.

### Analysis protocol

- [x] Verify original evidence. All 186 raw checksums passed. Record preservation hashes before analysis.
- [x] Recomputed paired quality differences, exact frontiers and timing components. At high ingestion rates, 89–95% of the added mean response time was dispatch queue delay. File sizes, GPU allocation and host memory have separate accounting.
- [x] Confirmed on the full ViDoRe v2 Economics Reports English test split with frozen methods. The preflight showed 20 GiB disk, 4.4 GiB available RAM and 3,793 MiB free VRAM. Allow 1 GiB disk, 4 GiB RAM and 2 GiB VRAM. Input files total 51.8 MiB. Keep all 452 IDs, including byte-identical pages and unjudged candidates.
- [x] Evaluated a lookup rule using mean nDCG@5 of the three original document splits under file caps of 7%, 13%, 26%, 51%, 55% and 100% of the target B0. Measure bytes on the target corpus without using its labels. Break exact ties by smaller files. Compare with the highest feasible precision (FP16, INT8, binary) and the best feasible method in hindsight. Evaluate the selector before considering deployment.
- [x] Checked device order with a counterbalanced 128-pair experiment. Recomputed all four validation metrics from rankings and labels. Tested a separate exploratory sweep over observed search-only CUDA allocation levels.
- [x] Produced five figures in vector and raster formats, five [comparison tables](phase5_results/tables.pdf), [CSV exports](phase5_results/), [reproduction steps](analysis5/README.md) and a [contribution and limitations assessment](PHASE5_RESULTS.md).

### Phase 5 review gate

- All 15 methods completed on Economics Reports in run `1798289738316587823`. All 870 ordered top tens agreed across scoring paths. The interrupted earlier attempt remains separate. Quality matched on all 11 overlapping methods, while P95 varied.
- INT8 lost 0.00016 mean nDCG@5 on the original splits. The new benchmark gave no clear advantage over FP16. Under high-rate ingestion 89–95% of added mean query time accrued before dispatch. Search-only memory reductions did not predict live peak memory.
- The file selector matched the best observed score at four of six new-domain caps. A fixed menu reproduced every new-domain choice. Keep F11 as a diagnostic. No learned selector or application changes are justified here.
- The original 3,756 tracked evidence and source files passed preservation checks. All 69 tests passed in each existing environment. The report identifies where the sample size, implementation or hardware limits interpretation.

**Approved by the owner.**

## Phase 6 — Working local application

1. Expose ingestion for PDFs and images, with local paths and page/thumbnail previews.
2. Connect search to the tested retrieval core and provide separate document and image results.
3. Allow selection of prepared compression variants and display actual memory/latency metrics.
4. Verify new-file searchability, offline operation after setup, and graceful handling of an exhausted memory budget.

**Deliverable:** small Gradio or Streamlit demo using the benchmarked code; no separate rewrite.  
**Gate:** the demo is functional on the target hardware and clearly distinguishes measured metrics from estimates.

### Phase 6 review gate

- [x] **6A · Persistent ingestion.** Added bounded PDF rendering, still image decoding, content-based IDs, per-file atomic publication, duplicate checks and local previews. Staged imports recover without modifying committed files.
- [x] **6B · Retrieval.** Reused LiveEncoder, the Phase 3 segment format, codecs and exact blocked scorer. INT8 is the default. All 15 document and three image methods are available. FP16 comparison reuses the same query and candidate IDs.
- [x] **6C · Interface.** Built [Folio](folio/README.md) with Streamlit and a local responsive component. Search, Library and Performance expose rankings, saved paths, previews, measured bytes, comparison savings, timing, RSS and CUDA allocation. The default library is separate from all benchmark stores.
- [x] **6D · Validation.** The [GPU and browser checks](PHASE6_RESULTS.md) passed on the RTX 2050. Tested offline operation, model switching, live PDF and image uploads, incremental search after reload, duplicate rejection, restart and recovery after an allocation failure. All seven app tests and 69 prior tests passed. Verified all 5,494 pre-existing research files in the preservation inventory.

**Ready for owner review.** Keeping all representations costs additional disk space. GPU work is serialized for the local demo. Only the literature review was authorized for Phase 7A.

## Phase 7 — Manuscript and artifact

### Phase 7A — Literature review and research gap validation

- [x] Matched the 20 original summaries to source PDFs and preserved [source checksums](phase7a/source_manifest.csv).
- [x] Reviewed publication records and technical claims, classified model and embedding compression separately and added 31 sources. See the [matrix](phase7a/matrix.csv) and [comparison](phase7a/comparison.csv).
- [x] Assessed the defensible contribution and conditions for further testing in the [review](PHASE7A_REVIEW.md), [searchable edition](phase7a/review.html) and [print edition](output/pdf/Phase7A.pdf).

**Approved.** The strongest supported contribution is a measurement study across distinct resource constraints. The original E5 describes individual traces. Phase 7A.1 addresses replication before interpretation.

### Phase 7A.1 — Cross-hardware experimental validation

- [x] Freeze the Phase 4 inputs, models, workloads and query order. Prepare a private, allowlisted Linux package with a pinned setup and [Windows WSL2 instructions](hardware/README.md).
- [x] Add bounded native GPU allocation probes, controlled allocator tests, power monitoring, four counterbalanced E5 blocks, low-rate ingestion-only controls and result validation.
- [x] Validate the package on the RTX 2050 on AC. Preserve the [interrupted trial](hardware/PAUSED.md) outside the comparison.
- [x] Verify the portable ZIP and run the archive checker. The [handoff](PHASE7A1_RESULTS.md) is ready for both Windows laptops.
- [x] Revalidate the returned RTX 3050 WSL2 archive with the frozen checker.
- [x] Audit the reported 4050 failed export separately. [Independent checks](PHASE7A1_AUDIT.md) reproduced one E1 near-tie inversion, no top-ten membership or metric changes, and recovered event-level results. Preserve the strict failure.
- [x] Bind the returned RTX 4050 metadata to all 124 jobs, replay the frozen checks and recover [nine additional tables](PHASE7A1_AUDIT.md#returned-rtx-4050-metadata) without rerunning benchmarks. Only E1 job 004 failed strict ordering. No metric changes were found.
- [x] Include RTX 4050 only as separately labelled secondary evidence under owner authorization. Keep the original validator and strict rejection unchanged.
- [x] Compare E1–E5 by system, including the same-block FP16 contrasts, memory budgets, throughput, queueing and exploratory paired intervals. Record limitations and [research readiness](cross_hardware/ANALYSIS.md#4-research-readiness).
- [x] Prepare [figures and tables](cross_hardware/Cross_hardware_figures.pdf), [CSV evidence and reproduction instructions](cross_hardware/README.md) and independent checks. Both Python environments passed 96 tests.

**Local acceptance.** Session `20261227T074629027545Z` passed 124/124 jobs on AC, including all 33 reruns. All 39,675 E1 rankings matched. One controlled FP16 allocation failed at the 256 MiB budget. Four E5 blocks finished, and the maximum high-rate P95 for 25% merging was 1,903.2 ms. The original single-run two-second observation did not generalize to that format. A clean unzip reproduced every result table.

**Gate.** The combined analysis is complete for owner review. The four E5 blocks per system support descriptive pilot comparisons only. No manuscript preparation without separate approval.

### Phase 7B — Manuscript and artifact preparation

Pending explicit approval after Phase 7A.1.

- Recheck the literature cut-off and publication status before submission. Use the Phase 7A source locators and preserve the stated evidence limits.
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
├── folio/                # local Streamlit application and checks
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
