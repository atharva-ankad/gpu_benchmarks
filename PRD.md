# Product and Research Requirements Document (PRD)

**Project:** Precision vs. Structure — Embedding Compression for Memory-Constrained Local Multimodal Retrieval  
**Author:** Atharva R. Ankad | Integrated M.Tech CSE (CDS), VIT Bhopal  
**Version** 1.8 · 27 December 2026  
**Companion** [Implementation plan](IMPLEMENTATION_PLAN.md)

**Phase 2 validated.** Both encoders passed the RTX 2050 feasibility checks (F1). Exact retrieval (F4) passed on three ViDoRe v1 test splits and both Flickr30k directions. CPU and CUDA returned identical ordered top tens for all 7,445 queries. See the [measured baseline](PHASE2_RESULTS.md) and [validation sequence](IMPLEMENTATION_PLAN.md#validation-sequence). The owner approved Phase 3.

**Phase 3 validated.** The [compression and insertion report](PHASE3_RESULTS.md) records measured savings for 46 searchable compressed indexes (F5) and live insertion checks with versioned snapshots (F6). These checks use rendered pages, images and captions. The owner approved Phase 4.

**Phase 4 measured.** The [experiment report](PHASE4_RESULTS.md) covers E1–E5 and the reproducible benchmark harness (F7). The largest stable real pools were 1,500 pages and 1,000 images. The physical memory limit remains unknown. The live trials covered 128 to 133 pages. The owner approved Phase 5.

**Phase 5 analyzed.** The [research report](PHASE5_RESULTS.md) compares E1–E5 and validates the document trade-offs on ViDoRe v2 Economics Reports. The offline F11 assessment found that a fixed menu reproduced the held-out choices. The owner approved Phase 6.

**Phase 6 validated.** [Folio](folio/README.md) supports offline PDF and photo ingestion (F2–F3), incremental search, preview and comparison (F8). See the [RTX 2050 validation](PHASE6_RESULTS.md) for limits, measurements and failure recovery.

**Phase 7A reviewed the literature.** The [assessment](PHASE7A_REVIEW.md) was approved.

**Phase 7A.1 adds cross-hardware validation.** Use the same frozen research inputs on the RTX 2050 under native Linux and the RTX 3050 and 4050 under WSL2. Verify E1 against the original ranked results. Repeat E2-E5, including common allocator budgets and independent runs of the live schedules. Preserve power, thermal and missing-monitoring context in the [portable protocol](hardware/README.md). The [RTX 2050 acceptance run](PHASE7A1_RESULTS.md) completed on AC. The two Windows laptops require external execution. Manuscript preparation awaits separate approval.

## 1. Problem

Local semantic search must handle growing collections of documents and images while remaining usable on consumer hardware. Visual document retrievers store multiple vectors for each page. These representations preserve fine-grained information but increase index storage, retrieval computation and memory pressure.

A laptop must also encode newly added files while responding to search requests. Compression may improve storage capacity, but its benefits can be offset by quality loss, decompression cost or expensive indexing.

## 2. Objective

Build a fully local, working semantic search application and use the same retrieval core to conduct a reproducible empirical study of embedding compression.

**Research question:** Under a fixed, measured memory budget, how do precision-based and structural embedding compression methods compare in retrieval quality, memory use, search latency and incremental ingestion performance, especially when ingestion and retrieval share a consumer GPU?

**Research contribution.** A controlled systems study comparing precision and structural compression from common visual embeddings. The study separates storage, resident and streamed memory, measures search and incremental ingestion on a shared consumer GPU, and identifies how waiting time changes practical recommendations. The [evidence and prior work](PHASE5_RESULTS.md#7-research-contribution-and-limits) support a benchmarking contribution. Algorithmic novelty and priority remain unestablished.

## 3. Hardware and constraints

| Item | Requirement |
|---|---|
| Primary device | RTX 2050, 4 GB VRAM; 8 GB host RAM; Linux |
| Secondary device | Optional additional GPU, if available; report separately |
| Runtime | Offline after downloading required models and datasets |
| Model training | None; frozen pretrained retrieval encoders |
| Memory | Stream datasets, store embeddings in disk-backed shards, bound batch sizes and temporary allocations |
| Research integrity | No invented results; distinguish real workloads from synthetic scalability tests |
| Publication | Target a legitimate, verified Scopus-indexed venue; acceptance/indexing cannot be guaranteed |

### 3.1 Hardware feasibility results

The laptop reported 3,792.6 MiB of CUDA memory and 7.5 GiB of host RAM. Each probe ran in its own process with Python 3.12.3, PyTorch 2.9.1+cu126, NVIDIA driver 620.85.02, FP16 inference and FP32 scoring.

| Encoder | Valid item vectors × dimension | Valid query vectors × dimension | FP16 bytes per item | Peak PyTorch allocated / reserved |
|---|---:|---:|---:|---:|
| ColModernVBERT | 1,149 × 128 per sample page | 21 × 128 | 294,144 | 962.7 / 1,064 MiB |
| SigLIP Base/16 | 1 × 768 per photo | 1 × 768 per caption | 1,536 | 415.2 / 434 MiB |

All valid vectors were finite and nonzero. Both probes ranked the matching example first and agreed with their reference scorers within tolerance. The [feasibility report](README.md) records latency, host RAM, NVML readings and loader warnings. These measurements cover the sample inputs only. Phase 2 measured retrieval quality on fixed test splits. Phase 4 measured budget-limited capacity and short live contention workloads.

## 4. Scope

### 4.1 Primary research track: documents

- Frozen encoder `ModernVBERT/colmodernvbert-merged`, pinned in the [document probe](scripts/probe_document.py).
- Inputs: PDF pages rendered to images, plus text queries.
- Output: one matrix of multiple vectors per page; a multi-vector query.
- Scoring: MaxSim (the sum, across query vectors, of their maximum similarity to valid document vectors).
- Evaluation: ViDoRe v1; begin with ArxivQA, InfoVQA and DocVQA. Select one ViDoRe v2 dataset as additional validation if resources permit.
- Compression: FP16 reference, INT8, packed binary, pruning, merging.
- This track drives the main research experiments.

### 4.2 Secondary track: images

- SigLIP Base/16 at 224 pixels, model ID `google/siglip-base-patch16-224`, pinned in the [image probe](scripts/probe_image.py).
- Inputs: images and text queries.
- Output: one pooled embedding per item.
- Evaluation: Flickr30k, with a documented standard evaluation split.
- Use cosine similarity on pooled image and text vectors. The tested processor pads captions to 64 positions and supplies no attention mask. Phase 1 verified scores against the model logits after reversing the learned scale and bias.
- Compression: FP16 reference, INT8, packed binary.
- Separate from the document index; not a shared embedding space.
- Evaluate text-to-image and image-to-text if feasible; prioritize text-to-image.

### 4.3 Explicitly out of scope

- Fine-tuning or training large models.
- LLM answer generation, RAG chat, video/audio search.
- Model-weight quantization as a research variable.
- Cloud embedding or retrieval services.
- Mandatory ANN database, web authentication, accounts, dashboards beyond the local demo.
- A claim that compression always increases accuracy or improves speed.
- A claim that the study is the first of its kind without supporting literature.

## 5. Functional requirements

| ID | Priority | Requirement | Acceptance criterion |
|---|---|---|---|
| F1 | Must | Model feasibility probe | Each selected model independently encodes a sample input and query on the target GPU; records valid output shape, dtype, bytes, latency and peak VRAM. |
| F2 | Must | Local document ingestion | Render PDFs page-by-page; persist stable document/page IDs, file paths, and embeddings in disk-backed shards. |
| F3 | Must | Local image ingestion | Encode supported images with stable IDs and metadata; preserve image/query compatibility. |
| F4 | Must | Exact baseline retrieval | Return ranked document results with blockwise MaxSim and ranked image results with similarity scoring; compare to a small reference calculation. |
| F5 | Must | Compression variants | Create and query compressed indices; preserve item IDs and relevance mapping; record actual bytes, compression parameters and build cost. |
| F6 | Must | Incremental insertion | Encode, compress and insert new items without rebuilding the entire index; newly committed items become searchable. |
| F7 | Must | Benchmark harness | Execute repeatable E1–E5 configurations, record raw results and environment metadata, and fail visibly on invalid runs. |
| F8 | Must | Local user interface | Add a PDF/image, run natural-language search, see ranked previews, select a prepared compression mode, and view measured latency/memory. |
| F9 | Should | CPU retrieval control | Search an equivalent corpus with CPU-resident embeddings; document scoring dtype, hardware and transfer costs. |
| F10 | Should | Workload stress handling | Record OOM, queue backlog, request errors and useful capacity; recover cleanly between isolated runs. |
| F11 | Could | Compression selector | Recommend a configuration using measured quality, latency and memory constraints; validate on held-out workloads. |

## 6. Architecture

```mermaid
flowchart TD
  A[Local PDF files] --> B[Page rendering]
  B --> C[ColModernVBERT]
  D[Local images] --> E[SigLIP]
  C --> F[Canonical document embeddings]
  E --> G[Canonical image embeddings]
  F --> H[Document compression variants]
  G --> I[Image compression variants]
  H --> J[Document index / MaxSim]
  I --> K[Image index / similarity]
  L[Text query] --> C
  L --> E
  J --> M[Ranked document results]
  K --> N[Ranked image results]
  J --> O[Benchmark and memory instrumentation]
  K --> O
```

### Implementation principles

- Use Python, PyTorch/CUDA, Transformers (or the documented compatible model adapter), NumPy or tensor shards, PyMuPDF, and PyNVML.
- Expose a consistent encoder interface for query/item encoding, a compressor interface, and an index/search interface.
- Persist a manifest with model revision, preprocessing, dtype, dimensions, page IDs, dataset split and compression parameters.
- Use inference mode; never silently truncate valid vectors. Explicitly exclude padded vectors from MaxSim.
- Use integer/packed storage as the persistent representation. Reconstruct only bounded scoring blocks when necessary; do not materialize the whole index in FP16.
- For append operations, use bounded chunks with a reader-visible committed version. Avoid repeated full-index concatenation.
- Load one encoder per experimental process when possible. The application may load/unload models by track; simultaneous cross-track GPU operation is not a requirement.
- Start with exact blockwise PyTorch retrieval; evaluate a compatible efficient MaxSim engine later if practical. No custom CUDA kernel required for the baseline.

## 7. Compression specification

Phase 1 verified FP16 inference for both encoders. Use this configuration for the planned B0 reference and record the scoring dtype separately. Casting FP16 output to FP32 does not establish FP32 inference accuracy.

| Variant | Mechanism | Approximate payload ratio vs FP16 |
|---|---|---:|
| B0 | Uncompressed FP16 | 1x |
| Q1 | Symmetric INT8; store quantization scales | 2x before scales |
| Q2 | Sign-based packed binary; specify reconstruction/scoring | 16x before scales/padding |
| P1/P2/P3 | Keep 50%, 25%, 12.5% of valid vectors | 2x / 4x / 8x |
| M1/M2/M3 | Merge/pool to 50%, 25%, 12.5% of valid vectors | 2x / 4x / 8x |

Start pruning with deterministic random selection (seeded); add a stronger similarity/diversity approach. Start merging with a documented pooling method; add similarity-based merging. Protect necessary model-specific vectors only if confirmed by the encoder protocol. Normalize representative vectors where the reference scoring requires normalization.

Binary format must be actually bit-packed, not a Boolean tensor. Begin with query-side floating-point scoring and bounded reconstruction; document scaling, sign convention, normalization, and accuracy impact. Use native quantized scoring if compatible later.

Report actual bytes, including scales, offsets, padding and metadata. Compare methods at common *measured* memory budgets; report unmatched operating points separately. An optional 16x structural point or hybrid method may extend comparison only after the fundamentals work.

## 8. Research experiments

| ID | Question | Required results |
|---|---|---|
| E1 | How much ranking quality is retained? | nDCG@5, Recall@1/5, MRR@10 for documents; Recall@1/5/10 and MRR@10 for images. Report absolute and relative change versus B0. |
| E2 | What capacity fits the memory budget? | Payload and index bytes, CPU RAM, GPU resident bytes, peak allocated/reserved VRAM, external GPU usage, largest stable corpus. |
| E3 | How quickly can a query complete? | End-to-end P50/P95/P99, query encoding and scoring time, decompression if separately measurable; CPU control. |
| E4 | What is the cost of inserting new content? | Preprocessing, encoding, compression, insertion time, pages/s or images/s, peak memory. |
| E5 | What happens under live contention? | Query latency, queue time, throughput, ingestion rate, index growth, memory peaks, failures and capacity under concurrent load. |

### E5: flagship experiment

1. Use document retrieval as the main workload. Set the initial corpus, query sequence, incoming-page order, arrival schedule, and initial memory budget.
2. Compare query-only, ingestion-only, low-rate concurrent ingestion, and higher-rate concurrent ingestion.
3. Actually encode and compress newly arriving pages; do not substitute precomputed vectors for the end-to-end ingestion workload. An insertion-only microbenchmark may be labeled separately.
4. Keep the same offered workloads, corpus sizes and requests across variants; log completed work, waiting times, errors and committed index version.
5. Define whether the workers use shared or separate CUDA streams and measure/interrogate overlap or interleaving. Ensure a query observes a consistent committed index state.
6. Test multiple corpus sizes and allocator limits if useful. A PyTorch allocation cap is not a simulation of a different physical GPU. Measure actual GPU runs separately.
7. Record failures as valid negative outcomes, not missing samples. Use isolated processes/configurations for fair peak-memory readings and clean recovery.

### Experimental controls

- Same encoder revision, input preprocessing, reference corpus, qrels, query set and ranking protocol across variants. IDs are unique; deduplicate correctly. Do not silently choose positive-containing subsets or remove negatives.
- Pin dataset and model revisions; record split, seed, hardware, drivers, Python/PyTorch/CUDA versions, GPU clock/power conditions where observable.
- Use warm-ups, correct CUDA synchronization for duration measurement, sufficient repetitions for tail percentiles, supported metrics, and repeated runs. Separate scoring-only and end-to-end performance.
- Fix or disclose scoring block size and batching policy. Keep uncompressed and compressed methods comparable.
- Measure PyTorch allocated and reserved memory and NVML process/device memory; state precisely which metric is reported. GPU allocator cache and device overhead differ from raw embedding payload.
- Use real corpus/distractor pages where possible. Synthetic scaling, if necessary, is separate from retrieval effectiveness evaluation.
- Select any compression thresholds or workload tuning on a development set; keep the evaluation set fixed. Report uncertainty (e.g., paired bootstrap CIs for accuracy; across-run variation for latency).
- Produce raw CSV/JSONL, configuration snapshots, plots and a run manifest. Never discard inconvenient outcomes.

## 9. Nonfunctional requirements and definition of done

- Local application can run without network access after setup.
- Query results and new-file insertion work end-to-end; both tracks remain separate.
- No unbounded RAM/VRAM growth from storing all variants or constructing full similarity tensors.
- Compression modes are transparent, with measured rather than estimated footprint displayed when possible.
- Unit tests cover scoring, padding masks, quantization packing, zero-norm vectors, stable IDs, and incremental visibility.
- Benchmark can be rerun from documented commands and configs. No personal documents or secrets committed to Git.
- At least the primary document-track experiments E1–E5, including failure analysis, are completed using valid data and actual measurements.
- Manuscript presents observed results, baselines, limitations and reproducibility details; supervisor reviews venue suitability and publication requirements.

## 10. Research deliverables

1. Working offline search application.
2. Retrieval and compression modules, test suite and reproducible experiment runner.
3. Raw results, plots, logs, experiment configurations and environment manifest.
4. Updated related work and a manuscript prepared for submission.
5. Code/artifact link or archive, subject to dataset and model licenses.

## 11. Key literature anchors

Use the [Phase 7A matrix](phase7a/matrix.csv) for version-specific findings and the [comparison table](phase7a/comparison.csv) for what the measured study adds.

- ModernVBERT (ICML 2026): https://proceedings.mlr.press/v306/teiletche26a.html
- Light-ColPali (ACL Findings 2025): https://aclanthology.org/2025.findings-acl.1003/
- DocPruner (preprint): https://arxiv.org/abs/2509.23883
- [HPC-ColPali](https://doi.org/10.5220/0013732500004000) (KDIR 2025). See S01 for conflicting storage arithmetic.
- Multi-Vector Index Compression in Any Modality (SIGIR 2026): https://arxiv.org/abs/2602.21202
- Prune-then-Merge (ACL Findings 2026): https://aclanthology.org/2026.findings-acl.1247/
- Structural Anchor Pruning (EMNLP 2026): https://aclanthology.org/2026.emnlp-main.216/
- FLASH-MAXSIM (EMNLP Industry 2026): https://aclanthology.org/2026.emnlp-industry.51/
- [As We May Search](https://doi.org/10.1145/3805713.3820402) (ICTIR 2026)
- Query-adaptive representation (24 December 2026 revision): https://arxiv.org/abs/2612.39255
- [VISTA](https://aclanthology.org/2026.emnlp-main.2135/) (EMNLP 2026)
- [PULSAR](https://aclanthology.org/2026.emnlp-industry.39/) (EMNLP Industry 2026)
- [StreamRAG](https://doi.org/10.1109/CCGRID64434.2025.00065) (CCGrid 2025)

The review supports a bounded comparison of storage, execution memory and live contention. Priority and algorithmic novelty remain unestablished.
