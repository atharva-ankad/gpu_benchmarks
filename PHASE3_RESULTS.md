# Phase 3 · Compression and incremental indexing

**Passed on 26 December 2026.** The 46 full compressed indexes passed sample searches on CPU and the RTX 2050. On the document sets, INT8 saved 48.44% of candidate file bytes and packed signs saved about 93.74%. Structural methods at the same retention level differed by at most three bytes. [All measurements](PHASE3_STORAGE.csv) include actual file and filesystem allocation sizes, scale and metadata costs, item and row counts, and individual build times.

## Storage

The denominator is the original Phase 2 candidate store for that direction, including NumPy headers and index metadata. The numerator includes all committed segment files, IDs, byte offsets, checksums, configuration and version state. The table reports logical file bytes, with the ratio calculated as B0 bytes divided by compressed bytes. The CSV also records allocated file blocks using `st_blocks × 512`. Neither count includes directory entries, model weights, shared dataset manifests, query inputs, result logs or temporary scoring buffers.

| Candidate store | B0 bytes | INT8 bytes | Ratio | Saved | Binary bytes | Ratio | Saved |
|---|---:|---:|---:|---:|---:|---:|---:|
| ArxivQA | 113,531,372 | 58,538,430 | 1.939× | 48.44% | 7,108,128 | 15.972× | 93.74% |
| InfoVQA | 92,616,146 | 47,753,997 | 1.939× | 48.44% | 5,800,853 | 15.966× | 93.74% |
| DocVQA | 136,950,285 | 70,613,878 | 1.939× | 48.44% | 8,571,905 | 15.977× | 93.74% |
| Flickr30k images | 1,570,776 | 795,124 | 1.976× | 49.38% | 118,158 | 13.294× | 92.48% |
| Flickr30k captions | 7,828,691 | 3,949,389 | 1.982× | 49.55% | 564,547 | 13.867× | 92.79% |

For example, ArxivQA INT8 stored 56,750,208 code bytes, 1,773,444 scale bytes and 14,778 metadata bytes. Each binary document row uses 16 bytes. The smaller Flickr30k image index has 96,000 packed bytes and 22,158 metadata bytes. Its 118,158 logical bytes occupied 139,264 bytes in filesystem blocks.

### Matched structural budgets

Each cell covers all four methods, from the smallest to the largest file size in bytes. They share identical retained row counts and payload sizes at each level. Method name length accounts for the remaining difference.

| Split | 50% retained | 25% retained | 12.5% retained |
|---|---:|---:|---:|
| ArxivQA | 56,806,832–56,806,835 | 28,437,352–28,437,355 | 14,264,829–14,264,832 |
| InfoVQA | 46,364,824–46,364,827 | 23,246,919–23,246,922 | 11,637,434–11,637,437 |
| DocVQA | 68,533,504–68,533,507 | 34,331,771–34,331,774 | 17,179,438–17,179,441 |
| Measured ratio | 1.998–1.999× | 3.984–3.992× | 7.958–7.972× |

INT8 costs more than the 50% structural point because each row also needs a scale. Binary has no matching structural point at these levels. Treat both as separate budgets. The structural methods apply only to multi-vector document pages.

## Representation and fairness

Every variant reads the same immutable, verified [Phase 2 stores](PHASE2_RESULTS.md). The source hashes, dataset and model revisions, preprocessing, method, factor and seed are in each index configuration. Candidate order and IDs stay intact. Query matrices stay FP16 until FP32 scoring. No method uses relevance labels for compression. Two separate Flickr30k stores support the two directions.

- **Q1, INT8.** Per valid row, divide the largest absolute component by 127 for the scale. Round scaled values to nearest, ties to even, and clamp to [−127, 127]. Store signed bytes followed by one little-endian FP32 scale per row within each item. Decode by multiplication. Document MaxSim uses the reconstructed components directly.
- **Q2, binary.** Encode nonnegative components as one, including zero. Pack least significant bit first, padding each row with zero bits. Both real dimensions are divisible by eight. Decode to ±1/√dimension. This preserves signs and discards relative component magnitudes. All image-track scores use normalized cosine.
- **P1–P3, pruning.** Keep the ceiling of the row count divided by 2, 4 or 8. Random selection uses a PCG64 permutation seeded from seed 42 and the stable item ID. Diversity selection starts closest to the centroid of unit rows and repeatedly selects the row with the lowest maximum cosine to those already chosen. Ties favor earlier rows. Both restore original order and keep the original FP16 values. Diversity selection uses linear working memory and takes more computation as the number of selections grows.
- **M1–M3, pooling and merging.** Use the same retained counts. Pooling groups consecutive valid rows into balanced intervals in encoder order. Merging selects uniformly spaced anchors, keeps each anchor in its own group, and assigns each remaining row by maximum cosine in 64-row blocks. Ties use the first anchor. Normalize sums of unit rows in FP32 and store FP16 representatives. If the sum norm is at most 0.000001, use the first group row or the anchor. Encoder order is not a verified spatial grid. No special-token protections were assumed.
- **Build cost.** Each CPU build reads source shards, compresses and writes durable segments. The CSV records one elapsed wall time per build, from 0.068 to 9.856 seconds, excluding model encoding, source setup and verification. Some builds overlapped other checks. Use these observations for reproduction planning only.

## Search and insertion checks

The CPU checked the first two queries in canonical order per candidate store. For each variant, an independent NumPy FP64 calculation scored every candidate using its reconstructed rows. The largest retained score errors were below 0.00000331 for MaxSim and 0.000000085 for cosine. Replaying those 92 searches on the RTX 2050 yielded the same ordered top tens as compressed CPU search, with maximum absolute differences below 0.00000382 and 0.00000012 respectively. Packed signs shared 5–8 hits with the original B0 top tens across the ten sampled queries. This small check cannot establish relevance loss or rank the methods by accuracy.

Search streams up to eight pages or 64 pooled candidates per block. Document MaxSim masks padding with negative infinity and processes 256-row tiles. Scores use FP32, breaking ties by ascending numeric ID. The search never reconstructs the complete index. ID bookkeeping grows with item count. CPU reconstruction, transfer and checksum checks have costs. File savings alone do not predict speed, RAM or VRAM savings.

The local Linux implementation writes a checksummed segment per batch. A file lock serializes writers. Atomic replacement of `HEAD` after segment synchronization publishes the new version. A snapshot reads only its committed segment prefix. A failure before publication leaves an invisible segment that the next writer can replace. An already committed ID cannot be replaced. Atomicity is per index and batch. There is no distributed locking, deletion, compaction or cross-index transaction.

Two separate GPU processes encoded a rendered train timetable and an astronaut fixture with its caption. Each disposable index started with two real Phase 2 candidates. The live item ranked first after the second commit in 15 document and six image/caption checks, including FP16 controls. The old snapshots still returned their original rankings. These tiny fixtures check visibility only. Separate tests forced competing writes, duplicate IDs, a paused commit, failed publication and a corrupt payload.

## Evidence

- The [reproduction commands](README.md#phase-3) use the existing environments. All 53 tests passed in each environment without skips. Byte checks covered 587 original Phase 2 files. The first candidate of each of the 46 indexes also reproduced byte for byte.
- The local run is `artifacts/phase3/1798286370415812874/`. The 46 indexes together contain 1,407,026,075 logical bytes. They are separate alternatives for review.
- Local records in `results/phase3/` are `storage-1798286370415812874.json`, `recheck-1798286370415812874-1798286512529000357.json`, `insert-document-1798286428329972579.json` and `insert-image-1798286463553602310.json`. The original Phase 2 results remain separate.
- Phase 4 has not started. Full quality, capacity, repeated timings, ingestion throughput and contention experiments await approval.
