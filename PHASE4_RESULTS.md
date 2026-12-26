# Phase 4 measurements · RTX 2050

26 December 2026 · [Run IDs](phase4_results/runs.json) · [Reproduction guide](experiments/README.md)

All results use the frozen Phase 2 encoders and FP16 query inputs with FP32 scoring. E1 and E2 read verified Phase 2 and Phase 3 stores. E3–E5 build disposable indexes using the same FP16 inputs, codecs, segment sizes and snapshot protocol for every method, including B0. Each suite uses a new directory and starts a fresh process per configuration. For E1 the unit of isolation is the task. All runs are local and offline.

## Pilot before scaling

The first attempt failed during warm-up. The compression timer exposed encoding but lacked decoding. After adding decoder delegation, the INT8 pilot ran ten queries alongside two real inserts starting from 16 pages. Three query service intervals overlapped an insertion. The largest observed encoder lock wait was about 755 ms. Search snapshots advanced from version 2 to 4 as the count grew to 18. Both the failed and successful trials are recorded.

## E1 · Full retrieval quality

[All metrics and paired losses](phase4_results/E1.csv) · [Document figure](phase4_results/figures/E1-document.svg) · [Image figure](phase4_results/figures/E1-image.svg)

| Task and metric | FP16 | INT8 | Binary | Merge at 25% |
|---|---:|---:|---:|---:|
| ArxivQA nDCG@5 | 0.74966 | 0.74992 | 0.71645 | 0.73219 |
| InfoVQA nDCG@5 | 0.86567 | 0.86493 | 0.83503 | 0.84157 |
| DocVQA nDCG@5 | 0.56040 | 0.56040 | 0.52053 | 0.54287 |
| Flickr30k caption → image Recall@1 | 0.7468 | 0.7470 | 0.6094 | — |
| Flickr30k image → caption Recall@1 | 0.8910 | 0.8910 | 0.7240 | — |

The blocked scorer reproduced every Phase 2 ordered B0 top ten across 7,445 queries. E1 evaluated 15 configurations per document split and three per image direction. All candidates, query IDs, judgments, cutoffs, tie rules and the original caption truncation policy are unchanged. A document block contains eight pages and 32 queries, with 256-row page tiles. A cosine block contains 64 candidates and up to 512 queries. Query padding contributes zero to MaxSim. Page padding is masked before taking maxima.

The CSV records each score, signed absolute loss (B0 minus variant), percentage-point loss, and relative loss (100 × loss / B0). Negative losses indicate observed gains. For example, binary lost 13.74 percentage points of caption-to-image Recall@1, or 18.40% relative to B0. INT8 gained 0.02 points on that task. Its 95% paired loss interval spans −0.28 to +0.24 points. Intervals use 1,000 paired query bootstrap samples with seed 42. They describe variability over these queries. They do not capture hardware variation or account for dependence between captions for one image.

## E2 · Storage, memory and tested capacity

[All 99 tested prefixes and memory snapshots](phase4_results/E2.csv) · [Document figure](phase4_results/figures/E2-document.svg) · [Image figure](phase4_results/figures/E2-image.svg) · [Per-index file accounting](PHASE3_STORAGE.csv)

| Page representation | 8 MiB limit | 64 MiB limit | Full payload MiB | Streamed peak MiB | Resident peak MiB | Peak process RSS MiB |
|---|---:|---:|---:|---:|---:|---:|
| FP16 | 37 | 295 | 327.11 | 12.63 | 350.26 | 943 |
| INT8 | 70 | 586 | 168.67 | 17.12 | 190.71 | 957 |
| Binary | 609 | ≥1,500 | 20.44 | 17.12 | 42.63 | 1,016 |
| Merge at 25% | 145 | 1,224 | 81.99 | 10.39 | 93.52 | 936 |

| Photo representation | 64 KiB limit | 512 KiB limit | Full payload MiB | Streamed peak MiB | Resident peak MiB | Peak process RSS MiB |
|---|---:|---:|---:|---:|---:|---:|
| FP16 | 42 | 341 | 1.46 | 8.50 | 10.16 | 860 |
| INT8 | 84 | 679 | 0.74 | 8.50 | 9.43 | 871 |
| Binary | 682 | ≥1,000 | 0.09 | 8.50 | 8.79 | 918 |

Counts are the longest real prefixes under each **GPU payload budget**. Each boundary is verified by cumulative byte offsets and a real allocation. The next item exceeds that budget unless the pool is exhausted. Images are in Flickr30k corpus order. Documents concatenate ArxivQA, InfoVQA and DocVQA in that order, with positional IDs mapped back to dataset and original ID. Prefixes of 128, 500, 1,000 and, for documents, 1,500 were also measured. No artificial corpus replication was used.

At each size, three searches over the resident byte buffer agreed with a streamed search for the same fixed query. The payload includes scales and packed bits. IDs and offsets stay on the host. Runtime overhead, scratch space and allocator reserves are outside the payload budgets. The two GPU peaks above are PyTorch peak allocations for full-corpus searches without an encoder. Streamed FP16 reads the canonical FP16 shards, while compressed blocks reconstruct on the host before transfer. The resident path decodes on the GPU in bounded blocks. The CSV reports allocated and reserved peaks, NVML process and device snapshots, and host RSS. Peak RSS is cumulative within each method process. NVML readings can miss transient peaks.

**Capacity limit.** Every representation searched all 1,500 pages and all 1,000 images in its respective unrestricted test. The physical out-of-memory threshold is unknown. The budget counts are exact for the tested order. They are not estimates of capacity for arbitrary datasets or other GPUs.

## E3 · Repeated search latency

[All timings by method](phase4_results/E3.csv) · [128-page figure](phase4_results/figures/E3-arxivqa.svg) · [1,000-photo figure](phase4_results/figures/E3-flickr30k.svg)

| Task | Method | End-to-end P50 | P95 | P99 | CUDA search P50 | CPU search P50 |
|---|---|---:|---:|---:|---:|---:|
| ArxivQA | FP16 | 136.0 | 144.4 | 159.6 | 120.5 | 95.9 |
| ArxivQA | INT8 | 112.9 | 116.8 | 136.3 | 97.7 | 73.7 |
| ArxivQA | Binary | 107.2 | 131.4 | 135.3 | 92.8 | 67.4 |
| ArxivQA | Merge at 25% | 50.2 | 58.5 | 74.6 | 34.1 | 25.6 |
| Flickr30k | FP16 | 24.3 | 29.3 | 33.7 | 19.3 | 16.9 |
| Flickr30k | INT8 | 27.2 | 30.6 | 40.0 | 22.4 | 19.5 |
| Flickr30k | Binary | 25.6 | 28.6 | 29.6 | 20.8 | 18.4 |

Times are milliseconds. Each configuration used three excluded warm-ups followed by four passes over the same 32 seeded queries. Each request encoded text live, took a snapshot and searched the disk-backed index on CUDA. CPU scoring immediately followed using the same query and snapshot. CUDA synchronized at timing boundaries. Search includes block reads, checksums, decoding, transfers where applicable and top-ten selection. The CSV separates query encoding, host vector decoding within each search, and per-repeat median ranges.

CPU scoring had a lower median in all ten configurations. CPU always ran second and could benefit from cached pages. The CPU numbers exclude text encoding. All 1,280 paired rankings matched. Compression raised median Flickr30k response time in both tested formats. Tail estimates have only 128 observations per method with repeated query IDs. No cold-start or independent-session latency claim follows.

## E4 · Live insertions

[All component timings, memory and growth](phase4_results/E4.csv) · [Document figure](phase4_results/figures/E4-arxivqa.svg) · [Photo figure](phase4_results/figures/E4-flickr30k.svg)

| Input | Method | Decode ms | Encode ms | Compress ms | Commit ms | Items/s | Growth bytes |
|---|---|---:|---:|---:|---:|---:|---:|
| Page | FP16 | 6.52 | 670.48 | 0.27 | 14.25 | 1.447 | 1,811,375 |
| Page | INT8 | 7.32 | 672.63 | 0.73 | 14.23 | 1.433 | 934,446 |
| Page | Binary | 6.37 | 666.36 | 0.82 | 14.40 | 1.448 | 114,086 |
| Page | Random 25% | 7.34 | 666.30 | 0.58 | 13.94 | 1.446 | 454,312 |
| Page | Diverse 25% | 6.01 | 670.59 | 5.26 | 13.85 | 1.430 | 454,312 |
| Page | Pool 25% | 7.03 | 667.68 | 1.27 | 14.23 | 1.442 | 454,312 |
| Page | Merge 25% | 7.55 | 662.31 | 3.16 | 14.84 | 1.421 | 454,312 |
| Photo | FP16 | 1.73 | 8.92 | 0.07 | 2.31 | 69.972 | 53,073 |
| Photo | INT8 | 1.88 | 9.07 | 0.12 | 2.45 | 66.847 | 28,593 |
| Photo | Binary | 1.72 | 8.92 | 0.09 | 2.29 | 69.623 | 6,929 |

Each cell in the four timing columns is a component median. Throughput uses elapsed batch time. Each configuration starts with 128 items and adds the next eight ArxivQA pages or 32 Flickr30k photos, each as its own durable commit. The same source files and order are reused across variants. The first incoming item also supplies an excluded warm-up and is encoded again during measurement. The ten runs committed 152 items in total.

Decode includes opening the staged original file and converting to RGB. Encode includes the processor, GPU inference, validation and output transfer. Compress includes conversion to the stored format, including validation for FP16. Commit covers the rest of the insertion call, including locking, checksums, durable writes and atomic publication. Source file extraction and model loading are outside timing. Pre-rendered benchmark pages do not measure PDF rendering. Growth counts the change in logical file bytes. These small batches provide observations of insertion cost, with limited resolution for per-item tail estimates.

## E5 · Queries during live ingestion

[All workload measurements](phase4_results/E5.csv) · [Response P95](phase4_results/figures/E5-query_latency_p95.svg) · [Encoder wait P95](phase4_results/figures/E5-query_encoder_wait_p95.svg)

The 16 configurations use the first 128 ArxivQA pages, then the next five pages in source order for each ingestion workload. Query workloads offer the same 30 queries at 200 ms intervals. The lower and higher arrival rates use 1,200 ms and 350 ms between pages. Ingestion-only uses 350 ms. Each mode and method has one independent process. The high rate finishes offering pages earlier, so the two schedules stress different portions of the query sequence.

One FIFO worker handles queries and another handles additions. Each has its own CUDA stream. Both use one frozen encoder, with a mutex around each model call through stream synchronization. Search and insertion can overlap, but two encodings cannot. Response time starts at scheduled arrival. Queue delay ends when the worker takes the request. Encoder lock wait is part of service time. A search pins a committed snapshot before encoding. Validation checks IDs, version progression and visibility of the original and final snapshots. No precomputed embeddings substitute for new pages.

The 30 requests correspond to a six-second offered window at five queries/s. Completed work per second in the CSV uses the actual elapsed interval to the last completion. When the final request finishes before six seconds, the reported rate can slightly exceed five. Drain time counts excess wall time beyond six seconds. The maximum backlog counts older requests waiting for dispatch at an arrival. Overlap is measured using host intervals bounded by stream synchronization. These intervals can include CPU work, so they cannot establish concurrent execution of kernels on the GPU.

| Method | Query-only P95 ms | Low P95 ms | High P95 ms | Done by 6 s, low / high | Peak queued, low / high | Drain ms, low / high |
|---|---:|---:|---:|---:|---:|---:|
| FP16 | 183.1 | 1,729.9 | 2,296.6 | 22 / 26 | 8 / 11 | 935 / 409 |
| INT8 | 153.5 | 979.3 | 2,046.5 | 28 / 30 | 4 / 9 | 174 / 0 |
| Binary | 139.5 | 1,009.1 | 2,021.3 | 29 / 30 | 4 / 9 | 55 / 0 |
| Merge at 25% | 71.2 | 676.1 | 2,209.3 | 30 / 30 | 3 / 11 | 0 / 0 |

All 360 queries and 60 additions completed. No version check failed. Every query-only run completed all 30 requests by six seconds. Ingestion-only rates were 1.59–1.64 pages/s for the five-page workload. Mixed runs completed 4.33–5.12 queries/s and 0.72–0.85 pages/s over the full elapsed interval. The last insertion was offered at 4.8 seconds in the low-rate case and at 1.4 seconds in the high-rate case. The high-rate runs had higher P95 response times even where more queries finished within the window.

High-rate P95 dispatch delays ranged from 1.82 to 2.10 seconds. P95 encoder lock waits ranged from 521 to 574 ms. Percentiles of components are not additive. High-rate runs all peaked at 977.7 MiB allocated and 1,718 MiB reserved by PyTorch. The live encoder and transient work remain present even with a small stored index. Each mixed run completed with 133 searchable pages. This is a tested live size, not a maximum sustainable concurrency or a physical capacity limit.

## Validation and limits

- The [raw archive](results/phase4/phase4-records-1798287872722745316.zip) contains both pilots and all 59 completed suite jobs, including hardware snapshots, console logs, configuration manifests and per-event JSONL. The first pilot failed before recording requests. [Checksums](phase4_results/checksums.sha256) cover 186 local files. Prior artifacts and code were checked against 3,545 pre-run hashes.
- All 64 tests passed in each existing Python environment without skips. Independent checks recalculated per-query quality from original relevance labels, verified capacity boundaries and checked paired latencies, schedules, commit counts and snapshots. All five CSV files and ten SVG charts regenerated byte for byte.
- The RTX 2050 ran with its existing driver and power settings. Telemetry is sampled, clocks were not fixed, and workloads ran sequentially in a fixed order. E3 reports repeated queries within one process per configuration. E4 and E5 each have one run per configuration. The 30-request E5 percentiles describe these short bursts. They cannot establish sustained service capacity or run-to-run uncertainty.
- The 25% structural methods share measured storage budgets to within three bytes per full document index. INT8 and binary have different file sizes. This report records the prescribed measurements. Phase 5 awaits approval.
