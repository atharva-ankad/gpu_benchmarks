# Phase 7A.1 cross-hardware analysis

**Research review · 2 January 2027**  
[Figure and table collection](Cross_hardware_figures.pdf) · [Reproduction guide](README.md) · [System records and source hashes](tables/systems.csv)

## Decision

**Ready for review as a bounded, descriptive systems study.** The two strictly validated systems independently support the same practical choice. Use INT8 when document retrieval quality and file size matter most. Consider merging to 25% when reducing the number of vectors matters more than retaining every point of quality. For photo search, FP16 had the lowest live latency and INT8 cut file size almost in half. The secondary 4050 evidence supports these directions. None of these conclusions requires pooling the 4050 with the validated systems.

The main contribution is a controlled comparison of **embedding compression** across persistent bytes, encoder-free search, live inference and search during incremental indexing. The frozen encoders and query representations are shared across formats. The measurements show why a storage ratio alone cannot predict either live memory or response time. No new compression algorithm, model-weight reduction, universal hardware ranking or automatic selector is claimed.

## Evidence and comparison rules

| System | Evidence | Execution | Linux-visible RAM | CUDA visible / free at pilot | Driver | Highest sampled temperature / power |
|---|---|---|---:|---:|---|---:|
| RTX 2050 | Strict | Native Linux, i5-11320H | 7.54 GiB | 3,792.6 / 3,716.5 MiB | 620.85.02 | 55 °C / 33.0 W |
| RTX 3050 | Strict | WSL2, i7-13620H | 7.60 GiB | 6,143.5 / 5,156.0 MiB | 566.14 | 87 °C / 58.0 W |
| RTX 4050 | **Secondary** | WSL2, i7-13620H | 7.57 GiB | 6,140.5 / 5,072.0 MiB | 621.14 | 60 °C / 87.2 W |

Both Windows hosts had about 16 GiB of physical RAM. Guest memory is the relevant quantity for the Linux workers. Hardware, drivers, processor, storage, cooling and OS differ. All sampled AC readings were positive. Temperature and power are sampled maxima, potentially at different times. The 3050 reached 87 °C. The logs cannot establish thermal throttling, a virtualization penalty or a cause for the timing differences. WSL2 lacked per-process NVML readings, so comparisons use PyTorch allocated memory, process peak RSS and observed wall time.

The 2050 and 3050 passed the frozen checks. Each completed 124 workers, all 39,675 ordered E1 top tens matched its Phase 4 reference and all 158,700 metric fields matched. The 2050 data come only from the clean AC session. The original interrupted session is excluded.

**Secondary 4050.** All 124 workers completed. The frozen validator rejected job 004. Flickr30k INT8 caption 24710 reversed two nonrelevant images at ranks 9 and 10. The other 39,674 orders, all top-ten memberships and every metric matched. A retrospective FP64 check on the 1,000-image gallery supported a numerical near-tie. A separate supplement restored the worker records. All retained fields matched byte for byte and all other job checks passed. The original failure remains. The supplement lacked an independent sender digest, and its omitted fields cannot be authenticated retroactively by the first ZIP. Every 4050 row, including E2–E5, remains secondary.

All comparisons use the same frozen inputs, revisions, methods, order and schedules. Results are reported by system. Each E1 comparison against the prior run uses the **same method**. Accuracy loss below compares **different methods against FP16**. Reusing the same judgments on three laptops adds reproducibility evidence, not independent quality samples.

## 1. Quality, storage and memory

![Document storage versus retrieval quality and Flickr30k Recall at one](figures/quality.svg)

These values matched on both strict systems. The separately checked secondary system reproduced them. Document quality is the equal-weight mean of ArxivQA, DocVQA and InfoVQA nDCG@5 over 1,445 queries. Each retrieval task uses its own 500-page gallery. The storage column sums the three indexes. E2 tests a 1,500-page prefix for memory. Percentages following structural methods denote retained rows, rounded up per page.

| Document format | Macro nDCG@5 | Change | Files MiB | Saved | E2 resident peak MiB | E2 streamed peak MiB |
|---|---:|---:|---:|---:|---:|---:|
| FP16 | 0.72524 | — | 327.20 | — | 350.26 | 12.63 |
| INT8 | 0.72508 | −0.00016 | 168.71 | 48.4% | 190.71 | 17.12 |
| Binary signs | 0.69067 | −0.03457 | 20.49 | 93.7% | 42.63 | 17.12 |
| Merge 50% | 0.72132 | −0.00392 | 163.75 | 50.0% | 178.88 | 12.64 |
| Random 25% | 0.63923 | −0.08601 | 82.03 | 74.9% | 93.52 | 10.39 |
| Diverse 25% | 0.70199 | −0.02325 | 82.03 | 74.9% | 93.52 | 10.39 |
| Pool 25% | 0.68681 | −0.03843 | 82.03 | 74.9% | 93.52 | 10.39 |
| Merge 25% | 0.70554 | −0.01970 | 82.03 | 74.9% | 93.52 | 10.39 |
| Merge 12.5% | 0.67684 | −0.04840 | 41.09 | 87.4% | 51.83 | 9.27 |

**The type of compression matters at similar sizes.** INT8 retained more quality than 50% merging while using 4.96 MiB more storage. At 25% retention, merging gained 0.06631 over random pruning and 0.01873 over pooling at nearly identical file sizes. Its 0.00355 advantage over diversity pruning is uncertain. The previous Phase 5 paired query bootstrap interval was −0.00700 to +0.01402. For INT8 minus FP16 it was −0.00075 to +0.00026. These are earlier exploratory intervals on the same queries. No equivalence margin was specified. Binary beat 12.5% merging on macro quality using about half its bytes, but lost substantially to INT8. [All methods](tables/documents.csv) · [Per-task scores](tables/accuracy.csv)

**Photos require a different decision.** For Flickr30k, FP16 / INT8 / binary Recall@1 was 74.68 / 74.70 / 60.94% for text to image and 89.10 / 89.10 / 72.40% in reverse. The 1,000-image stores occupied 1.498 / 0.758 / 0.113 MiB. INT8 saved 49.4% of an already small index. Binary lost 13.74 and 16.70 percentage points. Image tasks change the encoder, representation, scoring rule and data together, so this difference cannot isolate one cause. [Photo results](tables/images.csv)

![Store, resident, streamed and live memory compared](figures/memory.svg)

**Memory depends on the operation.** On both strict systems and separately on the 4050, INT8 cut full-resident document peak allocation from 350.26 to 190.71 MiB. Streamed search instead rose from 12.63 to 17.12 MiB. Live ArxivQA peak allocation remained 515.71 MiB for FP16, INT8 and binary, falling only to 508.98 MiB for 25% structural formats. Live photo search remained 412.62 MiB for all formats. Live insertion reached 968.54 MiB for pages and 424.35 MiB for photos. The 350 ms mixed workload averaged 977.67 MiB peak allocation for every tested format. Different gallery sizes and model paths prevent subtracting these measurements to estimate encoder size.

Host RAM also behaves differently. E3 document process peak RSS spanned 2,331–2,332 MiB on the 2050 and 2,250–2,251 MiB on the 3050. The secondary 4050 range was 2,269.85–2,270.41 MiB. In E2, binary's page process peak RSS **exceeded** FP16 by 71.7 and 81.1 MiB on the two strict systems, and by 84.1 MiB on the secondary system. Process high-water marks include previous steps in that process. They do not isolate a codec's incremental RAM cost. [E2 prefixes](tables/E2.csv) · [Live measurements](tables/E3.csv)

**Capacity has three definitions here.** All three systems reproduced the same prefix outcomes.

- With a 64 MiB **payload** allowance, FP16 held 295 pages, INT8 586, merge 25% 1,224 and binary all 1,500 available pages.
- Under a 128 MiB **allocator** cap, FP16 passed with 370 pages, INT8 with 750, merge 25% with 1,468 and binary with 1,500. With 256 MiB, FP16 ran out of memory at 1,044 pages. INT8 passed at 1,500. Each system passed the other 35 capped attempts. Larger caps changed the tested prefix, so this does not establish a maximum or a failure on the same 370 pages. The encoder was absent.
- In the **native probe**, the largest separately touched buffers were 2 GiB on the 2050 and 4 GiB on the 3050. Secondary 4050 also touched 4 GiB. Larger attempts were skipped to preserve 768 MiB free. No absolute capacity or physical residency follows. [Allocator outcomes](tables/limits.csv) · [Native probes](tables/native.csv)

## 2. Live search and incremental indexing

![P50 and P95 search latencies by system](figures/latency.svg)

E3 measures synchronized query encoding and GPU-path scoring after three warm-ups, using four passes of 32 seeded queries per configuration. Scores include host decoding. CPU control scoring follows the GPU path and is excluded from the reported latency. The four passes share a process. Document E3 uses 128 ArxivQA pages. Combining its times with 500-page E1 quality into a single measured frontier would misstate the experiment.

| P95 in ms | RTX 2050 strict | RTX 3050 strict | RTX 4050 secondary |
|---|---:|---:|---:|
| Pages · FP16 | 162.77 | 329.40 | 129.46 |
| Pages · INT8 | 117.61 | 316.63 | 114.39 |
| Pages · binary | 112.64 | 289.29 | 94.13 |
| Pages · merge 25% | 54.10 | 213.73 | 41.94 |
| Images · FP16 | 26.28 | 88.08 | 22.12 |
| Images · INT8 | 30.77 | 103.12 | 24.00 |
| Images · binary | 28.89 | 100.49 | 22.75 |

**Strict evidence.** INT8 reduced page P95 by 27.7% on the 2050 but only 3.9% on the 3050. Merge 25% reduced it by 66.8% and 35.1%. Mean document scoring fell from 124.7 to 34.0 ms and from 211.2 to 107.2 ms respectively. Fewer rows enter MaxSim. The measurements include reconstruction, transfer and scoring, so they cannot assign the change to kernels alone. Random pruning was fastest on the 3050 by P95 among these methods but had the lowest 25% quality.

Photo INT8 P95 **increased by 17.1% on each strict system**. Mean GPU-path host decode time went from 8.1 to 12.4 ms and 10.4 to 16.1 ms. On the 3050 mean encoding time also changed from 19.0 to 25.9 ms. The decoder is inside scoring, so these terms must not be added twice. The implementation reconstructs vectors for FP32 scoring. Native low-precision arithmetic was not tested.

**Secondary evidence.** The 4050 reduced page P95 by 11.6% for INT8 and 67.6% for merging, while photo INT8 P95 rose 8.5%. It had the lowest absolute E3 P95s. This does not establish a GPU-generation effect. E3 separately logged a CPU/GPU top-ten order difference on one query in each Windows session, repeated four times. Candidate sets and score checks passed. [Timing components](tables/components.csv) · [Changes from FP16](tables/live_vs_fp16.csv)

![Batch insertion rates by method](figures/indexing.svg)

| Batch throughput across methods | RTX 2050 strict | RTX 3050 strict | RTX 4050 secondary |
|---|---:|---:|---:|
| Pages/s | 1.43–1.47 | 1.52–1.66 | 2.32–2.53 |
| Images/s | 66.60–69.62 | 14.33–14.98 | 46.76–49.58 |

E4 measured a single eight-page or 32-image batch per format. The 3050 inserted pages faster than the 2050 but was much slower on photos. Mean FP16 photo service was 14.3 versus 69.2 ms respectively. Encoding accounted for 9.4 versus 35.3 ms and durable commit for 3.0 versus 26.8 ms. On the secondary system the corresponding means were 21.2, 7.5 and 12.2 ms. The records locate the cost but cannot isolate virtualization, storage, CPU or GPU effects.

The same eight pages grew FP16 by 1,768.92 KiB, INT8 by 912.54 KiB and merge 25% by 443.66 KiB. Encoding occupied most page service time. On the strict systems FP16 encoding averaged 675.7 and 622.1 ms while compression took under 0.5 ms. Greatly reduced growth need not increase ingestion throughput. [Batch data](tables/E4.csv)

## 3. Querying while adding pages

![Per-system means and ranges for independent E5 blocks](figures/concurrency.svg)

E5 starts from 128 pages with 30 queries offered 200 ms apart. Five pages arrive either 1,200 ms apart or 350 ms apart. These are short bursts. Each method has four independent process blocks with counterbalanced order, matching query-only and rate-matched ingestion controls. Use the mean of four run P95s and pair by block. Each run contains 30 dependent queries. QPS divides completed queries by time to last completion, so a finite run can exceed the nominal five per second.

| System and evidence | Format | Solo P95 ms | 1,200 ms spacing | 350 ms spacing | 350 ms QPS | Done by 6 s out of 30 |
|---|---|---:|---:|---:|---:|---:|
| 2050 strict | FP16 | 172.6 | 1,506.7 | 2,268.7 | 4.45 | 24.25 |
| 2050 strict | Merge 25% | 70.2 | 586.6 | 1,896.9 | 5.13 | 30.00 |
| 3050 strict | FP16 | 1,010.9 | 2,669.5 | 2,492.7 | 3.79 | 19.00 |
| 3050 strict | Merge 25% | 233.6 | 743.2 | 1,987.6 | 5.08 | 30.00 |
| **4050 secondary** | FP16 | 99.0 | 351.2 | 856.4 | 5.09 | 30.00 |
| **4050 secondary** | Merge 25% | 55.0 | 300.0 | 566.0 | 5.12 | 30.00 |

**Two comparisons give different answers.** Across four formats, two schedules and four blocks, every mixed P95 exceeded the same format's solo P95 on each strict system (32/32 per system). Yet merge 25% beat FP16 in all eight matched mixed blocks on each. At 350 ms spacing it reduced mean run P95 relative to FP16 by 371.8 ms on the 2050 and 505.1 ms on the 3050. Both systems finished all queries by six seconds with merging even as mean P95 approached two seconds. On the 3050 one merged run reached 2,134 ms. A mean below two seconds provides no service guarantee.

The 3050's FP16 query-only P95 ranged from 643 to 1,804 ms. Mean dispatch wait reached 648 ms in the slowest block versus 83–151 ms in the other three. That system already queued work in isolation. Its FP16 1,200 ms burst averaged a higher P95 than the 350 ms burst. This ordering held in only three of four blocks. The slower schedule also ends later, at 4.8 s versus 1.4 s, leaving less time to drain. Neither rate alone nor a sampled temperature explains the reversal.

**Secondary evidence.** The 4050 repeated both directional findings in 32/32 and 8/8 comparisons. The 350 ms merge advantage over FP16 averaged 290.4 ms. Merged P95 ranged from 315 to 700 ms, including a first block with 22 ms mean queue time versus 85–109 ms later. The mean masks real run variation. All requests finished within six seconds in these mixed trials.

![Added queue, encoder wait and total mean response time](figures/queue.svg)

At 350 ms spacing the increase in mean dispatch wait accounted for 87–95% of the added mean response time across formats on the 2050 and 96–97% on the 3050. Secondary 4050 values were 61–78%. The denominator is the paired change in mean latency, never the P95 change. Encoder calls share a mutex. The logs capture host queue and encoder waits but cannot identify kernel-level causes. In the slower 4050 schedule the encoder wait increase exceeded the dispatch increase for each format, so the queue observation is schedule-specific.

Ingestion can also suffer. Against matched ingestion alone, mean within-block median insert service for merging rose 1.6 ms on the 2050 and 55.4 ms on the 3050 at 350 ms spacing. Secondary 4050 rose 65.6 ms. Five additions per run and four blocks support exploratory comparisons only. [All E5 jobs](tables/E5.csv) · [Block contrasts vs FP16](tables/blocks_vs_fp16.csv) · [Paired controls](tables/paired.csv) · [Means, ranges and exploratory intervals](tables/concurrency.csv)

## 4. Research readiness

| Proposed use | Assessment | What would change the scope |
|---|---|---|
| Report a reproducible whole-system case study | **Ready for owner review.** Two strict replications and a separately labelled sensitivity check. No missing primary workload. | Retain hashes, the failed ZIP and the matched supplement. Disclose the post-hoc near-tie rule and avoid presenting three strict passes. |
| Compare compression decisions under specific budgets | **Ready within the measured galleries.** Report files, payload, allocator peaks and RSS separately. | A general selector would need pre-build predictions, held-out budgets and comparison against the simple format menu. |
| Report contention direction and observed variability | **Ready as a pilot.** All matched mixed comparisons increased P95. | For stable tail estimates prespecify precision, choose more independent blocks using pilot variance and test sustained arrivals. Report run-level intervals. |
| Claim a causal GPU speedup, universal winner or quality equivalence | **Unsupported.** One laptop per configuration, uncontrolled system differences, one random seed and no equivalence margin. | Match OS, drivers, power and storage where feasible. Repeat E3/E4 independently, vary pruning seeds and match quality and latency galleries. Use an external comparator for competitive claims. |
| Guarantee capacity or service levels | **Unsupported.** Prefix tests, skipped probes and short bursts cannot establish either. | Sweep sizes at fixed caps with explicit failure criteria. Run sustained, rate-controlled concurrency trials. |

The defensible contribution is the measured separation between representation size, runtime memory and search delay under simultaneous updates. The repeated E5 pilot strengthens this claim. It does not validate an admission policy or show why one laptop is faster. No further benchmark is required for the narrow descriptive claims. Manuscript preparation remains pending explicit approval.
