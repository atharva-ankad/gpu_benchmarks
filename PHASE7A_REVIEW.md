# Phase 7A · Literature review and gap assessment

27 December 2026 · Decision record for owner review · Precision vs. Structure

[Printable review](output/pdf/Phase7A.pdf) · [Searchable review](phase7a/review.html) · [Evidence matrix](phase7a/matrix.csv) · [Comparison table](phase7a/comparison.csv) · [Original file checksums](phase7a/source_manifest.csv)

## What the evidence supports

**Keep the contribution focused on measurement.** A smaller index can fit more pages in GPU memory while requiring more temporary memory during streamed search. Even a fast search in isolation can develop a long response tail when the same GPU also encodes new pages. Our data show both effects on one RTX 2050.

### The gap that remains

For a fixed visual retriever on a 4 GiB laptop GPU, which representation would one choose if the constraint changes from file storage to resident allocation, streamed allocation or response time during page arrivals? The studies reviewed here do not resolve that decision for the same frozen candidates, query set and scoring rules across these execution modes. This is a bounded empirical question. A different device alone would be a weak contribution.

### Where prior work comes closest

- [Prune-then-Merge](https://aclanthology.org/2026.findings-acl.1247/) (A16) already measures visual retrieval quality, index reduction and encoding overhead. [VISTA](https://aclanthology.org/2026.emnlp-main.2135/) (A18) jointly measures quality, size and latency. [Jha et al.](https://arxiv.org/abs/2603.22434) (A31) compare training-free pruning with merging on text and code.
- [PULSAR](https://aclanthology.org/2026.emnlp-industry.39/) (A20) is the closest systems precedent. It reports an estimated 60.2% reduction in stored vector payload, development load tests, production search and refresh lag. Its 156 ms production median measures vector search. Its 43 s P95 measures change-to-searchable lag. Neither is our scheduled-arrival query P95.
- [StreamRAG](https://doi.org/10.1109/CCGRID64434.2025.00065) (A26) already studies coordination and tail latency. [OdinANN](https://www.usenix.org/conference/fast26/presentation/guo) (A28) studies search stability during insertion. Our distinguishing control is replaying the same offered requests across four candidate formats with live encoding, snapshot checks and separate wait intervals.

### Decision for the research contribution

Defend the measured changes in practical choices across resource limits and the observed live traces. Drop claims of a first compression comparison, first concurrent index, new codec, optimal selector, general GPU speedup or universal ranking. The [comparison table](phase7a/comparison.csv) identifies the overlap and the evidence boundary for each question.

## Correcting the architecture

**The application has two retrieval paths.** Each aligns a query with candidates in its own representation. Search results stay separate. There is no joint document-photo index, generator, answer-quality evaluation or shared score calibration.

### Pages and queries

[ColPali](https://openreview.net/forum?id=ogjBpZ8uSi) introduced visual page retrieval with late interaction (A13). The deployed [ColModernVBERT](https://proceedings.mlr.press/v306/teiletche26a.html) checkpoint (A15) produces variable numbers of valid 128-dimensional rows. [ColBERT](https://doi.org/10.1145/3397271.3401075) (A01) supplies the scoring principle. Each query row takes its best dot product over valid page rows, then the scorer sums those maxima. Padding is masked. The page's row count is neither fixed at the probe length nor a verified spatial grid.

### Photos and captions

[SigLIP](https://arxiv.org/abs/2303.15343) (A09) yields a single 768-dimensional vector per item here. Evaluation uses normalized cosine in each direction on Flickr30k. Sigmoid describes a training objective. The displayed score is not a probability. Row pruning and pooling have no analogous target in this stored representation.

### What actually changes

- **Model compression** changes network parameters, activations or internal computation. S05-S08, S13 and S18 describe such interventions. S17 surveys them. None supplies a storage ratio for our candidate files.
- **Precision compression** stores signed INT8 components and an FP32 scale per row, or one packed sign bit per component. A document row costs 256, 132 or 16 payload bytes for FP16, INT8 or signs. Magnitudes are discarded for signs. Decoding precedes FP32 scoring against unchanged queries. We benchmarked neither Hamming search nor native INT8 matrix operations.
- **Structural compression** keeps 50%, 25% or 12.5% of page rows, rounded up. Seeded random selection and cosine diversity retain original rows. Consecutive pooling and cosine assignment to spaced anchors form normalized representatives. Each variant operates independently on the [same originals](PHASE3_RESULTS.md).
- **Execution** uses exhaustive blocked scans over the chosen representation. Approximate shortlisting, fused kernels and graph maintenance (A03, A06, A18-A19, A23-A28) change the work being timed. The [Folio demo](PHASE6_RESULTS.md) serializes GPU work and stores comparison variants. Its total library size and request handling differ from the experiments.

## Decisions from the completed runs

**Storage, resident search and streaming give different answers.** The following measurements come from the [project tables](phase5_results/methods.csv). File size covers all three stores. nDCG@5 is an equal-weight mean over three separate 500-page searches with 1,445 queries in total. Memory is peak CUDA allocation for search without the encoder.

| Candidate format | nDCG@5 | Files MiB | Resident MiB | Streamed MiB |
|---|---:|---:|---:|---:|
| FP16 | 0.72524 | 327.20 | 350.26 | 12.63 |
| INT8 | 0.72508 | 168.71 | 190.71 | 17.12 |
| Packed signs | 0.69067 | 20.49 | 42.63 | 17.12 |
| Merge to 50% | 0.72132 | 163.75 | 178.88 | 12.64 |
| Merge to 25% | 0.70554 | 82.03 | 93.52 | 10.39 |
| Merge to 12.5% | 0.67684 | 41.09 | 51.83 | 9.27 |

### Which budget binds?

INT8 saves 48.44% of file bytes. It misses a strict half-size cap, which 50% merging also narrowly exceeds once file overhead is counted. Under 170 MiB both fit. Under 165 MiB only the latter of the two fits. Under 11 MiB of streamed search allocation, 25% merging fits while packed signs fail despite much smaller files. This implementation transfers reconstructed FP32 blocks for quantized formats and streams the baseline in FP16. The [capacity study](PHASE4_RESULTS.md) stopped at available data. It never located a physical GPU limit.

### How much quality evidence is there?

The [paired analysis](phase5_results/paired.csv) puts INT8 minus FP16 at -0.00016, with a 95% bootstrap interval of [-0.00075, +0.00026]. This supports a small observed difference. Equivalence would require a justified margin. At 25%, merging beat consecutive pooling by 0.01873 [0.00913, 0.02837]. Its difference from diversity was 0.00355 [-0.00700, 0.01402].

On [Economics Reports](phase5_results/economics.csv), one additional v2 task with 452 pages and 58 queries, the merge advantage over diversity rose to 0.08067. INT8 stayed close to FP16. Task composition changed too. On [Flickr30k](PHASE5_RESULTS.md), signs lost 13.74 and 16.70 Recall@1 percentage points for caption and image queries respectively. Changing model, metric and task together prevents a causal modality claim.

## Search during page arrivals

**All four formats crossed two seconds at P95 in the short high-rate trace.** With 25% merging, all 30 queries finished within six seconds despite a 2.21 s P95. A completion count can hide waits experienced by individual users.

| E5 response from scheduled arrival | Solo P95 ms | Low P95 ms | High P95 ms |
|---|---:|---:|---:|
| FP16 | 183 | 1,730 | 2,297 |
| INT8 | 153 | 979 | 2,047 |
| Packed signs | 140 | 1,009 | 2,021 |
| Merge to 25% | 71 | 676 | 2,209 |

### What was held fixed?

Each [E5 workload](phase4_results/E5.csv) starts with 128 ArxivQA pages. Query arrivals are 200 ms apart. Mixed runs add five real pages spaced 1,200 ms or 350 ms apart. Each worker has its own stream. A mutex serializes calls to the shared encoder through synchronization. Each search pins a committed snapshot. Mixed runs finish with 133 pages. Visible size can vary by request. The isolated ingestion control uses only the 350 ms spacing.

### What was observed?

At the higher rate, dispatch delay accounted for 89-95% of the [increase in mean response time](phase5_results/contention.csv). For merging, about 746 of 839 extra milliseconds accrued before dispatch and another 88 ms waiting directly for the encoder. A delayed worker can propagate waits to later arrivals. Component percentiles cannot be added. These traces locate elapsed time but cannot identify a root cause or establish kernel overlap.

### Where comparison must stop

- Each cell has one process trial, 30 queries per query workload and five insertions per ingestion workload. The faster burst ends earlier and allows more drain time. No sustained capacity, SLA or reproducible method ordering follows.
- [E3](phase4_results/E3.csv) used 128 pages with live query encoding. E1 used 500 per task. Economics timed a common gallery with cached queries. These timings cannot be combined into a matched live accuracy-latency curve.
- [E4](phase4_results/E4.csv) measured about 1.42-1.45 pages/s with median encoding around 662-673 ms. All tested page formats peaked at 968.54 MiB allocated during insertion. Savings in candidate bytes alone give no reliable inference about ingestion throughput.

## Which tests would change the claim?

**No new run is needed to document the observed cases.** If live contention will be a central comparative finding, repeat E5 before drawing conclusions about typical tail behavior. That is the highest-value extension. No new experiment was run in Phase 7A.

### Priority 1 · Reproduce the live effect

Use independent process blocks with counterbalanced or randomized format and mode order. Reset the same initial snapshot. Pair the query IDs, arrivals, page IDs and warm-up policy within each block. Preserve the two burst schedules, solo controls, synchronization and commit checks. Add the slower ingestion-only control if comparing insertion harm at both rates.

Start with a variance pilot and choose the final number of blocks from a prespecified interval-width target. Keep the short burst result separate from a longer repeated-arrival test if claiming sustained performance. Report run-level paired changes, intervals resampling whole blocks, completions, queue depth, drain time and failures. Thirty dependent requests inside one run are not thirty independent replications.

### Only if the claim expands

- **Causality.** Compare the live path with a matched replay of pre-encoded additions, controlling commit times and visible snapshots. Change the scheduling rule separately and trace GPU work if claiming contention inside a kernel. Otherwise describe the measured waits only.
- **Stable codec rankings.** Repeat random pruning over independent seeds to generalize beyond seed 42. Repeat live search in independent processes on the same gallery as quality to claim an end-to-end frontier. Prespecify a practical quality tolerance before claiming equivalence.
- **Superiority or scale.** A matched external method such as hierarchical pooling (A07) is needed for a competitive claim. A second device and larger sustained workloads are needed for hardware or scaling claims. Neither is required for this single-device case study.

### Defer the selector

The [held-out assessment](PHASE5_RESULTS.md) required costs measured after building the variants. A fixed menu reproduced the choices. [Faiss](https://doi.org/10.1109/TBDATA.2025.3618474) (A30) already explores empirical trade-offs. A new selector would need to predict feasibility before a build and beat the menu on independent workloads after profiling cost and violations. The current evidence favors retaining the simple menu.

## How the review was checked

**This is a targeted evidence audit through 27 December 2026.** It covers all 20 records in the original 54-page summary and 31 additions. Source IDs preserve the original numbering S01-S13 and S15-S21. The source skips 14. Page 15 is blank. The [manifest](phase7a/source_manifest.csv) records the untouched summary and the 20 corresponding local originals.

### Selection and verification

Started with the supplied PDFs, followed references from the retrieval papers and project reports, and searched publisher records, ACL Anthology, CVF, PMLR, OpenReview, arXiv and DOI metadata. Search themes included visual document pruning and merging, multi-vector quantization, MaxSim memory, local retrieval, online updates, concurrent search and ingestion, and parameter tuning. Preference went to peer-reviewed primary reports with directly relevant comparisons. Workshop, industry, companion, thesis, survey and preprint records retain their source type.

Checked the retained claims against the indicated versions, preserving metric cutoff, comparator and units. The [matrix](phase7a/matrix.csv) gives page or table locators where available. A proceedings record and an author PDF can differ. For A04, A25 and A29 only the abstract-level design claim is used. S17 is secondary evidence. Its underlying examples were excluded from the empirical comparison. Unsupported architectural recommendations were discarded. Reported results have not been independently replicated.

### Discrepancies that affect interpretation

- **S01.** The [draft](https://arxiv.org/abs/2506.21601v2) calls its results estimates. The [published paper](https://www.scitepress.org/Papers/2025/137325/137325.pdf) changes authorship and results. Section 3.2 equates 512 divided by 1 with 32. At 100,000 documents and 50 patches each, 128 FP32 components take 2.56 decimal GB. One byte per patch gives .005 GB before overhead, leaving the claimed .08 GB unexplained. A 512-entry codebook needs at least nine bits per unrestricted ID. Do not treat those ratios as verified measurements.
- **S07-S08.** BinaryViT's starred configuration changes which layers stay in full precision. Bi-ViT reports Swin-T at 50.7% in the ablation text and 55.5% in Table 2. Keep the configurations separate.
- **S11.** [As We May Search](https://arxiv.org/abs/2606.29652) Table 5 reverses the original FiQA takeaway. Dense nDCG@10 was .545, ahead of BM25 at .263 and hybrid at .512.
- **A21.** A future conference header alone cannot establish publication. The revised preprint remains provisional.

### Review boundary

This search cannot prove priority or exhaust every venue. Related versions are linked, and record counts do not represent independent replications. The decision for review is whether to retain a descriptive case study or authorize a targeted repeat of E5. Manuscript drafting remains paused.
