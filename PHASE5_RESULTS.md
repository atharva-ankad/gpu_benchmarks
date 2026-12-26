# Phase 5 · Compression under storage and live-service constraints

26 December 2026 · RTX 2050 laptop · [Comparison tables, PDF](phase5_results/tables.pdf) · [Reproduction guide](analysis5/README.md) · [Original measurements](PHASE4_RESULTS.md)

**INT8 is the strongest default when about half the original storage is available.** It retained the original document nDCG@5 to within 0.0002 on average. If fewer rows must be scanned, 25% merging and diversity pruning were competitive. When live pages arrived in bursts, every tested format exceeded two seconds at P95. A smaller index alone did not prevent a backlog.

## 1. What the measurements support

| Constraint | Evidence-based choice | Boundary of the recommendation |
|---|---|---|
| Reference fidelity | FP16 | The only unchanged representation. Keep it for reproducibility and as a scoring control. |
| About 169 MiB for the three document stores | INT8 | 168.71 MiB of files. A strict 50% cap excludes it because its scales also occupy space. |
| About 164 MiB | Merge to 50% | 163.75 MiB. The small mean difference from INT8 is uncertain. |
| About 83 MiB and small interactive scans | Merge or diversify to 25% | Merge had higher mean quality. Diversity had the lower observed ArxivQA P95. The difference in quality is uncertain. |
| About 21 MiB for all 1,500 pages | Packed binary | Smallest files. Mean nDCG@5 fell by 0.03457. Confirm on the target domain before accepting the loss. |
| Streaming scratch-space pressure | Reduce row count | A 12.5% representation peaked at 9.27 MiB in search alone. This excludes the encoder and CUDA process overhead. |
| Flickr30k photos | FP16 for uncompressed fidelity or INT8 for storage | Binary lost 13.74 percentage points of caption-to-image Recall@1. INT8 raised median response time. |
| Live P95 below one second | No tested method qualified at the higher input rate | At the lower rate, 25% merging and INT8 measured 676 and 979 ms. A single short run cannot guarantee a service level. |

These are observed operating points. File caps, resident vector bytes, allocator peaks and total process memory answer different questions. For example, the 83 MiB file option needed 93.52 MiB of allocated CUDA memory for the full resident search, excluding model inference.

## 2. Quality at matched and unmatched sizes

The three original document splits contribute equally to the mean. Each split uses every page, the official relevance mappings and the original FP16 queries. The 1,445 queries are paired by ID **within** each split. Parenthetical percentages denote rows kept per page, rounded up. The table combines the quality of three separate retrieval tasks with the bytes needed to keep all three stores. It does not score a combined 1,500-page relevance task.

| Method | Mean nDCG@5 | Recall@1 | MRR@10 | Files MiB | Resident peak MiB | Stream peak MiB |
|---|---:|---:|---:|---:|---:|---:|
| FP16 | 0.72524 | 0.6491 | 0.7099 | 327.20 | 350.26 | 12.63 |
| INT8 | 0.72508 | 0.6485 | 0.7096 | 168.71 | 190.71 | 17.12 |
| Binary | 0.69067 | 0.6152 | 0.6792 | 20.49 | 42.63 | 17.12 |
| Merge (50%) | 0.72132 | 0.6419 | 0.7057 | 163.75 | 178.88 | 12.64 |
| Random (25%) | 0.63923 | 0.5492 | 0.6240 | 82.03 | 93.52 | 10.39 |
| Diversity (25%) | 0.70199 | 0.6226 | 0.6879 | 82.03 | 93.52 | 10.39 |
| Pool (25%) | 0.68681 | 0.5988 | 0.6704 | 82.03 | 93.52 | 10.39 |
| Merge (25%) | 0.70554 | 0.6241 | 0.6908 | 82.03 | 93.52 | 10.39 |
| Merge (12.5%) | 0.67684 | 0.5944 | 0.6619 | 41.09 | 51.83 | 9.27 |

[All 15 methods and frontier flags](phase5_results/methods.csv) · [Four quality metrics](phase5_results/quality.csv) · [Paired differences](phase5_results/paired.csv)

**What is distinguishable?** The paired intervals below are 95% percentile intervals from 2,000 query resamples per task, with equal task weights and seed 42. They describe query variability on these fixed tasks. They are exploratory, without adjustment for multiple comparisons. They do not estimate variation over new domains, random pruning seeds or hardware.

- INT8 minus FP16 was −0.00016 [−0.00075, +0.00026]. Only two queries changed nDCG@5, one up and one down. Lower ranks or IDs can still change. This is not an equivalence test.
- For the same 25% payload, merging gained 0.06631 [0.05356, 0.07911] over random pruning and 0.01873 [0.00913, 0.02837] over pooling. Its gain over diversity pruning was 0.00355 [−0.00700, 0.01402]. The data do not establish an ordering between the latter two methods.
- At the most aggressive structural setting, binary averaged 0.01383 [0.00263, 0.02522] above 12.5% merging while using about half its bytes. This comparison is between different budgets. ArxivQA alone reversed the ordering by 0.00039.
- On Flickr30k, INT8 changed Recall@1 by +0.02 points for caption queries and zero for image queries. Binary lost 13.74 and 16.70 points respectively. Its respective relative losses were 18.40% and 18.74%. The photo task, scoring function, encoder and representation all change together. These results cannot isolate why binary lost more there.

![Frontiers of mean quality versus GPU allocation](phase5_results/figures/memory.svg)

*Figure 1.* The dashed line connects non-dominated observations. A point is dominated if another method is no worse on either axis and strictly better on at least one. The resident panel uses a log scale. The right panel uses a linear scale. Markers can overlap. Figures use point estimates, so an apparent frontier does not certify statistical separation.

The **resident peak and payload frontiers** both contain binary, 25% merging, 50% merging, INT8 and FP16. The **streamed peak frontier** contains 12.5% merging, 25% merging and FP16. An exact file-byte calculation also places 50% pooling on the file frontier because its method name saves three bytes across the three indexes versus merging. Treat that as metadata noise. Structural methods at the same retention have exactly the same vector payload.

In E2, streamed FP16 reads half-precision rows. The compressed path reconstructs FP32 blocks before transfer. On this implementation the INT8 and binary paths both peaked at 17.12 MiB, above FP16's 12.63 MiB. This is a property of these code paths. No native packed search kernel was tested. In the resident test, IDs remain on the host and only bounded scoring blocks are reconstructed. Process RSS for the full document workloads ranged from about 933 to 1,016 MiB. Packed binary had the highest RSS even though it had the smallest payload. RSS is a process high-water mark and cannot attribute that difference to a particular allocation.

Under a 64 MiB resident payload cap, FP16, INT8 and 25% structural methods held 295, 586 and 1,224 pages respectively. Binary fit every available page. Under a 512 KiB photo payload cap the corresponding precision counts were 341, 679 and at least 1,000. These are real prefix counts under the stated order. The physical GPU limit was never reached.

## 3. Search and insertion are different workloads

![Search latency and live compression time](phase5_results/figures/systems.svg)

*Figure 2.* The structural methods here retain 25%. Left panels show live query encoding and search, with P50 and P95 drawn from four passes of 32 requests. Right panels isolate codec time from live insertion. Axes differ across panels. [Component means](phase5_results/timing.csv) · [Original search percentiles](phase4_results/E3.csv) · [Insertion records](phase4_results/E4.csv)

- On 128 ArxivQA pages, P95 was 144.42 ms for FP16, 116.81 for INT8 and 131.38 for binary. Among measured structural methods it ranged from 52.98 ms for diversity to 58.52 for merging. Their mean GPU-path host decoding times were 7.17–7.68 ms per query, versus 27.26 ms for FP16. Reducing rows also reduces the work presented to MaxSim. These measurements do not separate kernel, transfer and filesystem effects.
- On 1,000 photos, INT8 increased mean end-to-end time by 2.76 ms. Host decoding within search increased by 3.71 ms while other components partly offset that increase. For binary the corresponding changes were +1.08 and +3.33 ms. The timing decomposition supports a reconstruction cost. It does not show that a native quantized kernel would behave similarly.
- Document batch throughput spanned only 1.42–1.45 pages/s. Median live model encoding took 662–673 ms. Diversity at 25% used 5.26 ms for compression versus 3.16 for merging, 1.27 for pooling and 0.58 for random selection. Across the three offline builds, those same codecs took 11.10, 5.77, 2.53 and 2.62 seconds respectively. Builds read existing embeddings. Live insertions also decode, encode and synchronize durable writes.
- Photo throughput ranged from 66.85 to 69.97 items/s. Inserting 32 items grew the index by 53,073 bytes for FP16, 28,593 for INT8 and 6,929 for binary. Inline IDs and per-commit overhead reduce the binary saving for these small appends. For eight pages, growth was 1,811,375, 934,446 and 114,086 bytes respectively. The single batches provide no evidence of a reliable throughput gain.

The gallery size matters. E3 used 128 ArxivQA pages, while E1 scored 500. Combining those numbers into a single accuracy–latency curve would give an untested operating point. Section 5 uses a shared gallery for both axes. The Flickr30k caption task did use the same 1,000-image gallery. Its (Recall@1, live P95 ms) pairs were FP16 (0.7468, 29.30), INT8 (0.7470, 30.58) and binary (0.6094, 28.56). All three are on the observed frontier, but a 0.74 ms tail difference offers weak support for sacrificing that much recall.

**Variation and memory.** In E3, the ArxivQA binary median varied from 106.1 to 123.9 ms across four passes, spanning the INT8 range of 112.5–113.2 ms. Photo FP16 medians varied from 22.4 to 25.9 ms. These are within-process repeats. With the text encoder loaded, live peak CUDA allocation was 515.71 MiB for all three document precision formats and 508.98 MiB for the structural methods. Photo search used 412.62 MiB for each format even though their respective file sizes were 1.498, 0.758 and 0.113 MiB. Photo resident peaks without the encoder were 10.16, 9.43 and 8.79 MiB. During insertion, all formats peaked at 968.54 MiB on pages or 424.35 MiB on images. The corresponding process RSS ranges were 2,437–2,438 and 2,113–2,114 MiB. These measurements rule out scaling live memory estimates by the compression ratio.

## 4. When indexing competes with search

![Solo and mixed response time with incremental time breakdown](phase5_results/figures/contention.svg)

*Figure 3.* Left, P95 response time from scheduled arrival. Right, changes in **mean** time against the same requests in isolation. The marker includes all components, so it can fall inside the stack when encoding or search gets faster. [Paired components and rates](phase5_results/contention.csv) · [All modes and memory](phase4_results/E5.csv)

| Method | Solo P95 ms | Low P95 ms (factor) | High P95 ms (factor) | QPS loss low / high | Finished by 6 s low / high |
|---|---:|---:|---:|---:|---:|
| FP16 | 183 | 1,730 (9.45×) | 2,297 (12.54×) | 14.13% / 7.09% | 22 / 26 |
| INT8 | 153 | 979 (6.38×) | 2,047 (13.33×) | 3.77% / −0.18% | 28 / 30 |
| Binary | 140 | 1,009 (7.23×) | 2,021 (14.49×) | 2.14% / 0.81% | 29 / 30 |
| Merge (25%) | 71 | 676 (9.50×) | 2,209 (31.05×) | −0.07% / −0.02% | 30 / 30 |

**Why throughput hides delays.** Both mixed workloads offered 30 queries at five per second and added the same five pages to 128. At 350 ms between pages, the last page arrived at 1.4 s. At 1,200 ms it arrived at 4.8 s. The earlier burst left more time to drain before the six-second boundary. With 25% merging the high-rate run completed every query by six seconds even though P95 increased by 2.14 seconds. The ratio is especially large because the solo time was small. Rates use time to last completion. Tiny negative losses provide little evidence of a speedup.

**Where the time went.** At the higher rate, 89–95% of added mean latency accrued before the query worker took the request. FP16 added 1,316 ms on average, including 1,256 ms waiting for dispatch and 71 ms waiting for the shared encoder. Encoding and scoring fell by 7.5 and 2.5 ms. For 25% merging the corresponding total, dispatch and encoder waits increased by 839, 746 and 88 ms. Separate streams permit work to overlap, but the mutex serializes model calls through synchronization. Host intervals cannot establish kernel overlap or isolate the cause of the backlog. The direct evidence favors investigating scheduling and admission control before optimizing the codec for this workload.

**Ingestion cost.** Relative to ingestion alone on the same 350 ms schedule, median insert service increased by 1.33% for FP16, 0.63% for INT8, 4.43% for binary and 8.16% for merging. Each estimate uses just five inserts. The high-rate runs all peaked at 977.7 MiB allocated and 1,718 MiB reserved. All 360 queries and 60 inserts across modes completed and passed snapshot checks. Mixed runs reached 133 searchable pages. The [first pilot](PHASE4_RESULTS.md) exposed a missing decoder wrapper, corrected before the full suites. One trial per cell and 30 queries per tail estimate cannot establish sustained throughput, an SLA or a stable winner among the high-rate methods.

## 5. Validation on a new document benchmark

We froze the methods and evaluated the full [ViDoRe v2 Economics Reports English test split](https://huggingface.co/datasets/vidore/economics_reports_eng_v2/tree/d4fba7cf3d620c42810d961435afcfaaa0678e8d). It contains 452 page IDs, 58 queries and 907 positive judgments, each graded 2. Queries have 1–113 relevant pages. The 197 unjudged candidates remained in the gallery and receive zero gain. Three groups of identical images account for 26 extra copies, all unjudged. No page matched an original document split by image-byte hash. This check cannot exclude related content or model pretraining overlap. Many queries have multiple positives, so Recall@1 measures the fraction recovered and can be small even for a relevant first hit.

The existing ColModernVBERT adapter took 379.59 s for pages and 0.85 s for queries. Each candidate format used the same segment layout, including FP16. All methods scored the original query vectors in FP32. We timed one synchronized single-query search per ID after three warm-ups, with no encoder resident. This tests file reading, verification, decoding, transfer, MaxSim and ranking. It excludes query encoding and differs from E3. The same process tested methods sequentially in seeded order. Peak allocated bytes reset for each method. Cached reservations can persist across methods.

![Quality against actual file size and latency on Economics Reports](phase5_results/figures/validation.svg)

*Figure 4.* Both panels use the same 452 candidates and 58 queries. Sign denotes packed binary. Labels give retained rows. The plot uses log-scaled costs. [Every measured point](phase5_results/economics.csv)

| Method | nDCG@5 | Files MiB | Warm search P95 ms | Peak allocated MiB |
|---|---:|---:|---:|---:|
| FP16 | 0.60408 | 120.36 | 509.0 | 18.00 |
| INT8 | 0.60419 | 62.07 | 391.1 | 18.00 |
| Binary | 0.58207 | 7.53 | 353.1 | 18.00 |
| Merge (50%) | 0.59774 | 60.24 | 256.2 | 13.51 |
| Merge (25%) | 0.57591 | 30.18 | 133.6 | 11.27 |
| Merge (12.5%) | 0.54930 | 15.10 | 80.9 | 10.15 |

The observed latency frontier, from fastest to most accurate, was pooling at 12.5%, random at 12.5%, merging at 12.5%, 25% and 50%, then INT8. Random and merging at 12.5% differed by less than one millisecond. The size frontier was binary, 50% pooling, 50% merging and INT8. Pooling saves just one metadata byte compared with merging. Binary had higher observed quality than 25% merging and used a quarter of its file space, yet its P95 was 2.64× as long. INT8 edged FP16 by 0.00012, too little to establish a real gain.

![Paired effects across the original and additional benchmarks](phase5_results/figures/contrasts.svg)

*Figure 5.* Each difference is the first method minus the second. Structural methods retain 25%. Horizontal intervals use paired bootstrap resampling. A unit on the horizontal axis is 0.01 nDCG@5. The much smaller held-out query set leaves wide intervals.

**What transferred.** INT8 stayed close to FP16, with a paired difference of +0.00012 [−0.00230, +0.00264]. Merging at 25% beat pooling by 0.05776 [0.01942, 0.09723]. Its advantage over random pruning narrowed to 0.01493 [−0.02833, 0.05998]. Binary's difference from FP16 was −0.02200 [−0.05814, +0.01485]. The new data alone cannot resolve that loss.

**What changed.** Merging at 25% gained 0.08067 [0.02940, 0.13689] over diversity pruning here, compared with 0.00355 on the original tasks. At 50%, pooling minus diversity went from −0.00461 [−0.01232, +0.00251] to +0.04072 [0.00869, 0.07420]. The original ordering was uncertain. Merging at 25% minus binary changed from +0.01487 [0.00419, 0.02546] to −0.00616 [−0.05100, 0.03881]. An ordering change in the sample does not establish a domain effect. Neither page content nor the number of positives was independently varied, so the cause remains open.

**Run integrity.** The first attempt, `1798289471199597401`, terminated with exit 143 after 11 complete methods. Its last checkpoint still says running. We preserved it and excluded it from the tables. The complete [run](results/phase5/1798289738316587823/run.json) reproduced all four quality metrics for those methods. Their P95 changes ranged from −11.37% to +7.50% relative to the partial run. No timing averages combine attempts. In the complete run all 870 ordered top tens agreed with the independent blocked scoring path within 0.0001 score tolerance. Recomputing the four metrics from the saved IDs and judgments also passed.

### Does running CPU second explain the E3 result?

E3 ran CPU scoring second and found lower CPU medians in every configuration. We repeated the 128-page ArxivQA comparison on 16 seeded queries in two passes, reversing device order for each query. The four-thread CPU path was faster in **128 of 128** paired scans with identical ordered top tens. When CPU ran first its median was 95.7 versus 117.9 ms for FP16 and 23.6 versus 33.2 ms for 25% merging. The [order control](phase5_results/order.csv) also includes INT8 and binary. A consistent second-position advantage cannot fully explain these results. These are warmed, small, disk-backed scans without model inference. The test did not isolate reads, launch overhead or transfers. It cannot establish a general CPU advantage or explain the photo timings.

## 6. Does a budget selector add research value?

**A lookup table is useful for planning. These results give little reason to train or deploy an adaptive selector.** We evaluated a file-budget rule and separately examined actual GPU allocation. Both require target costs measured after constructing the variants. Neither predicts whether an unseen index will fit before building it.

### File limits

The rule maximizes the mean nDCG@5 on the other original document tasks among configurations that fit the target file limit. It breaks exact score ties by smaller files. Economics Reports used all three original splits for training. Target labels were used only to evaluate choices and compute the best feasible score in hindsight. Regret means that best score minus the chosen score. The precision control tries FP16, INT8 and binary in that order. The six fractions were set before the new scores. They sample codec boundaries and should not be read as a distribution of real user budgets.

| Cap as share of target FP16 | Selected on Economics | nDCG@5 | Gain over precision control | Regret |
|---|---|---:|---:|---:|
| 7% | Binary | 0.58207 | 0 | 0 |
| 13% | Binary | 0.58207 | 0 | 0 |
| 26% | Merge (25%) | 0.57591 | −0.00616 | 0.00616 |
| 51% | Merge (50%) | 0.59774 | +0.01567 | 0 |
| 55% | INT8 | 0.60419 | 0 | 0 |
| 100% | FP16 | 0.60408 | 0 | 0.00012 |

- Leaving out one original split at a time, the rule matched the best feasible score at 15 of 18 points. Mean gain over the precision control was 0.00754 and mean regret was 0.00008.
- On Economics Reports the rule matched four of six points. Mean gain was 0.00158 and mean regret was 0.00105. The gain at 51% has a paired interval of [−0.02707, +0.05877]. Only the two middle caps differed from the precision control. The six decisions reuse the same queries.
- A simple menu derived from the original splits tries FP16, INT8, 50% merging, 25% merging, then binary. It made the same six choices on the new domain. This is a diagnostic comparison. The menu was derived after examining the original tasks. Its agreement shows how little adaptation the tested budgets required. [All 24 decisions](phase5_results/selector.csv)

### GPU allocation limits

An exploratory [second sweep](phase5_results/gpu_selector.csv) used the four distinct peak CUDA allocations measured on Economics Reports. At about 10.15, 11.27 and 13.51 MiB the original scores selected 12.5%, 25% and 50% merging respectively. Each matched the best observed target score for that limit. None of the precision formats fit those three limits. At 18.00 MiB the rule selected FP16, 0.00012 behind INT8. A fixed menu with 12.5% merging as a final fallback matched all four choices.

These are **search-only allocation thresholds**. The common segmented reader decodes even FP16 to FP32, whereas the original E2 FP16 stream reads half-precision shards. Neither measurement budgets the driver, allocator cache or live model. During the E5 burst every tested format had the same peak allocation and missed a one-second P95 target. A selector constrained only by memory cannot resolve that case.

A stronger research test would estimate costs before building indexes, enforce joint memory and tail-latency limits, and compare against this fixed menu on independent devices, workloads and repeated arrival patterns. It should report violations, regret, profiling cost and cases with no feasible choice. Until such evidence exists, keep the transparent rule as an offline diagnostic.

### Reproducibility checks

The full test suite passed in both existing environments, 69 tests each. SHA-256 verification covered 3,756 original source and evidence files and all 186 entries in the earlier raw manifest. A separate reconstruction from the saved events and tables produced byte-identical CSVs, analysis metadata, figures and comparison PDF in this environment. The local [Phase 5 raw archive](results/phase5/phase5-records-1798289738316587823.zip) preserves both attempts. The [checksum manifest](phase5_results/checksums.sha256) also records the local benchmark and embedding manifests. Preserving the partial attempt brought the total Phase 5 benchmark and index footprint to about 1.3 GiB.

## 7. Research contribution and limits

**Proposed contribution.** A reproducible systems comparison for exact visual retrieval on a 4 GiB consumer GPU. It connects three decisions that produce different rankings of the same methods.

1. Which representation preserves ranking quality for a measured byte budget? The experiment reuses the same candidate embeddings and queries, matches the structural payloads and treats scale and metadata costs explicitly.
2. Which memory is constrained? The measurements separate persistent bytes, resident search, host-streamed search and live encoder workloads. Binary's file advantage did not carry through to streamed allocation. Compression also had little effect on live insertion throughput.
3. Which resource limits interactive use? A matched sequence of genuine page arrivals, query-only and ingestion-only controls, committed versions and per-request timings exposes delays that throughput alone hides. In this configuration the dominant measured increase occurred before query service began.

**Where novelty might lie.** Existing papers already cover [patch pruning and merging for visual document retrieval](https://arxiv.org/pdf/2506.04997), [multimodal compression under fixed vector budgets](https://arxiv.org/pdf/2602.21202) and [adaptive pruning followed by merging](https://aclanthology.org/2026.findings-acl.1247/). [VISTA](https://aclanthology.org/2026.emnlp-main.2135.pdf) also reports quality, storage and latency. Simultaneous updates and search have precedent in graph ANN systems such as [FreshDiskANN](https://arxiv.org/abs/2105.09613). Parameter selection on measured performance also has precedent in [Faiss](https://github.com/facebookresearch/faiss/wiki/Index-IO,-cloning-and-hyper-parameter-tuning).

The potentially distinctive part is the combination of matched visual representations, measured memory in several execution modes, and live ingestion with a shared encoder on constrained hardware. The strongest evidence is the change in practical recommendations across those conditions. The literature check was targeted and included abstract-level evidence for Prune-then-Merge. It cannot establish priority. No new compression algorithm, selector algorithm or first-of-its-kind claim is warranted.

**Limits on interpretation.** One laptop, one encoder per track, exact disk-backed scans, a single deterministic seed per method and small real pools limit generalization. The [codec specification](PHASE3_RESULTS.md) describes the exact pooling, diversity and binary reconstruction choices. The results say little about learned pruning, optimized integer kernels, ANN indexes or dedicated ingestion devices. The caption truncation policy remains unchanged. Raw RSS, NVML snapshots, allocator reservations and live tensor peaks have distinct scopes. Clock variability, page cache, task order and repeated requests matter. Only document retrieval received additional domain validation. Concurrency was tested at one small live size on ArxivQA. Larger galleries, repeated independent sessions and a second device would be required to claim robust capacity or predict a different machine's latency.

The evidence supports a **benchmarking and systems study**. Phase 5 ends here for owner review.
