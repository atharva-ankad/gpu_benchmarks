# Phase 7A.1 external archive audit

2 January 2027 · Retrospective analysis · Original protocol and archives preserved

**Recovery completed without rerunning benchmarks.** The RTX 2050 and 3050 passed the frozen validator. The RTX 4050 retained one strict E1 order failure. The original event archive and matching metadata now support a separately labelled secondary analysis of E1–E5. Keep the original rejection in primary reporting. No ranking, score, threshold or original archive was changed.

## Returned RTX 4050 metadata

The [combined audit](phase7a1_supplement_review/summary.json) pairs trial `20270102T035049224205Z` with `transfer/metadata-20270102T035049224205Z.zip`. Its locally measured SHA-256 is `0a5740654ecf7b4fee0b0eaf7f4c1f3eb7d9f231956462eff5f76dde69fd01a8`. No separate sender digest accompanied the ZIP. All member CRCs, 124 metadata checksums, the original archive digest and the projection of 251 original files matched. All 124 records reproduced the retained job fields byte for byte. These checks establish internal consistency. The original ZIP cannot independently authenticate fields omitted at export.

- All jobs identify an NVIDIA GeForce RTX 4050 Laptop GPU with 6,438,780,928 visible VRAM bytes, compute capability 8.9, WSL2, driver 621.14, CUDA build 12.6 and Python 3.12.3. The WSL guest reported 8,126,648,320 bytes of RAM. Windows reported 16,387,248 KiB. Keep these quantities separate.
- The pinned environment, seed, FP32 scoring, source descriptors and workload settings passed checks against the protocol and validated controls. All 322 periodic samples and 349 worker snapshots reported AC. The Windows systems used different driver versions, so any comparison is descriptive at the system level.
- With the original raw rows and recovered metadata joined in memory, the frozen verifier stopped on E1 job 004. Running its job checks independently gave 123 passes and that one rejection. The 124 successful worker exits describe execution. The strict order check describes reproducibility.
- All six event-derived CSVs matched the earlier audit byte for byte. A second offline pass also reproduced all nine supplemental tables byte for byte. The historical key `4050-reported` and original ZIP's null GPU field are retained for traceability. The recovered identity is recorded under `supplement.identity`.

| Recovered 4050 evidence | Observed outcome |
|---|---|
| [Native allocations](phase7a1_supplement_review/supplement_native.csv) | 1–4 GiB touched successfully. The 5 GiB test was skipped to preserve headroom. This does not establish maximum capacity. |
| [Controlled budgets](phase7a1_supplement_review/supplement_limits.csv) | 35 of 36 passed. FP16 documents at 256 MiB reached the allocator limit with 1,044 items. This is a measured outcome under the cap. |
| [E2](phase7a1_supplement_review/supplement_E2.csv) | 99 prefix measurements with store and allocator counters |
| [E3](phase7a1_supplement_review/supplement_E3.csv) and [E4](phase7a1_supplement_review/supplement_E4.csv) | 10 search and 10 insertion configurations, including measurement-window peaks and ingestion growth |
| [E5](phase7a1_supplement_review/supplement_E5.csv) | 80 jobs in four independent blocks, [20 means](phase7a1_supplement_review/supplement_E5_means.csv), [32 paired contrasts](phase7a1_supplement_review/supplement_paired.csv) and [eight effect summaries](phase7a1_supplement_review/supplement_effects.csv) |

No new run is indicated for recovery. Keep unavailable telemetry missing and report the original E1 failure adjacent to any tie-aware analysis. Review inclusion before presenting a combined comparison.

## Independent verification

The [audit](hardware/audit.py) reads ZIP members without extraction. It checks fixed archive SHA-256 values, member hashes and CRCs, the frozen code and input manifests, schedule, exit records, sampling windows and job configuration. The packaged validator rechecked the RTX 2050 and 3050 controls and all frozen inputs. The original [validator](hardware/validate.py) and deployment ZIP are unchanged. See [machine-readable evidence](phase7a1_audit/summary.json) for the filenames, hashes, rank lists and disagreements.

All three sessions recorded 124 successful worker exits. The failed export contains a completed session and a failed **validation** record. Its 252 checksummed members were intact. The three sessions have 367, 432 and 322 AC-positive periodic samples respectively. No sampled power loss was found. Sampling cannot exclude every interruption. The failed export retains Windows host information and memory counters, but omits its GPU name and software identity. The returned metadata confirms the original attribution.

| Return | Strict E1 order matches | Same top-ten sets | Changed metric values | Maximum absolute score difference by ID |
|---|---:|---:|---:|---:|
| 2050 | 39,675 / 39,675 | 39,675 | 0 / 158,700 | 0 |
| 3050 | 39,675 / 39,675 | 39,675 | 0 / 158,700 | 8.94 × 10⁻⁸ |
| 4050 | 39,674 / 39,675 | 39,675 | 0 / 158,700 | 8.94 × 10⁻⁸ |

Each row is one query–method evaluation, including repeated queries across methods. For each return I checked 396,750 top-ten scores against Phase 4 by candidate ID, checked FP16 order against Phase 2, recomputed per-row metrics directly from the frozen relevance judgments in both directions, and checked all 51 task–method aggregates. Document metrics are nDCG@5, MRR@10 and recall@1/5. Image metrics are MRR@10 and recall@1/5/10. All exact metric comparisons passed. This tests reproducibility of each method against **its own** frozen ranking. Compression can still change effectiveness relative to FP16.

Replaying the unchanged accuracy function on the archived events with independently derived FP16 differences, counts and means raised `E1 rank or score drift at flickr30k int8 query 24710` in job 004 only. The original failure record says only `ValueError`. This confirms a sufficient reason for rejection. The subsequent check with the recovered worker fields reproduced the same rejection.

## The disputed ranking

Flickr30k caption-to-image INT8 query `24710` has one judged relevant image, `2338791560`, ranked first throughout. Both swapped images are nonrelevant under the supplied labels. All four metrics equal 1.0 before and after.

| Source | Image 83493458 | Image 4910374312 | Rank 9 |
|---|---:|---:|---|
| Phase 4 / 2050 | 0.055540680885315 | 0.055540665984154 | 83493458 |
| 3050 | 0.055540680885315 | 0.055540673434734 | 83493458 |
| 4050 | 0.055540669709444 | 0.055540673434734 | 4910374312 |
| CPU FP64 cosine | 0.055540681804544 | 0.055540659377369 | 83493458 |

I normalized the frozen FP16 query and the decoded INT8 image vectors in FP64, then recomputed cosine over **all 1,000 candidates**. This isolates scoring precision on the same representation. The FP64 gap is 2.243 × 10⁻⁸. The recorded 4050 gap is one local FP32 step (3.725 × 10⁻⁹) in the opposite direction. FP64 rank 11 is `4786476156`, separated from rank 10 by 0.0003407724. The observed rankings agree on membership.

This is a numerical near-tie. FP64 separates the scores. [PyTorch 2.9](https://docs.pytorch.org/docs/2.9/notes/numerical_accuracy.html) documents platform and batching differences. [NVIDIA](https://docs.nvidia.com/cuda/floating-point/index.html) explains how floating-point dot products can vary with operation ordering. The records do not identify a particular GPU instruction, kernel, driver or WSL behavior as the cause.

## Proposed secondary decision rule

Retain strict order as the original outcome. Report ordered agreement, set agreement, per-ID score drift and effectiveness separately. [McSherry and Najork](https://www.microsoft.com/en-us/research/publication/computing-information-retrieval-performance-measures-efficiently-in-the-presence-of-tied-scores/) address IR evaluation under tied scores. [Lin and Yang](https://arxiv.org/abs/1807.05798) discuss repeatability and deterministic tie breaking. Neither establishes a tolerance for this hardware. Keep the existing numeric-ID rule for exactly equal scores. Avoid rounding scores or silently reordering raw rankings.

1. Require identical query coverage and candidate sets, valid sorted unique hits, exact recomputed metrics, and the original per-ID absolute tolerances of 10⁻⁵ for images and 10⁻⁴ for documents.
2. For an isolated adjacent inversion of two nonrelevant images, use a task-specific FP64 check. Exclude query 24710 from calibration. For each validated control compute absolute residuals on 4,999 other Flickr30k INT8 queries × 10 hits. The maxima were 6.127 × 10⁻⁸ and 7.197 × 10⁻⁸. Use their maximum B capped at 10⁻⁵. The failed return does not set B.
3. Require all ten reference and returned scores within B of FP64, the same FP64 top ten and pair positions, and all three pair gaps ≤ 2B. Two scores can each move by B in opposite directions. Require the FP64 10–11 gap > 2B. Reject membership changes, relevant-item moves, multiple or chained inversions, and uncertain cutoffs. No generalization to other methods or tracks.

The pair passes this **post-hoc sensitivity check**. The largest top-ten residual on that query was 3.583 × 10⁻⁸, below even the smaller control maximum. The empirical bound is descriptive. One of the 49,990 other 4050 scores exceeded B (8.494 × 10⁻⁸, query 144366, image 7130336193). That query retained its entire FP64 top-ten order and met the original tolerance. I kept B unchanged. Freeze any prospective rule before new runs and test it on independent hardware. Keep the original failure visible even if a secondary analysis is accepted.

## What the first export contained before supplementation

| Evidence per device | Recovered from the returns | Missing from the failed ZIP alone |
|---|---|---|
| [E1](phase7a1_audit/E1.csv) | All rankings, per-ID scores and derived effectiveness | Original worker metadata |
| [E2](phase7a1_audit/E2.csv) | 99 prefix observations, payload, resident and peak counters, three passes, ordered hits | Controlled budgets, full store and filesystem allocation summaries |
| [E3](phase7a1_audit/E3.csv) | 1,280 requests, ordered repetitions and timing percentiles | Warm-up metadata and original measurement-window peaks |
| [E4](phase7a1_audit/E4.csv) | 152 inserts, service times and throughput | Initial and final file totals and measurement-window peaks |
| [E5](phase7a1_audit/E5.csv) | 1,760 events, 80 jobs, all four blocks, response and queue times, throughput | Original growth, overlap summaries and measurement-window peaks |
| [Pilot](phase7a1_audit/pilot.csv) | 12 events | Native VRAM allocation probe |

I checked offered IDs, counts, timestamps, queue and service identities, append versions and query snapshot visibility. The pilot schedule was checked against the validated 2050 pilot. Each validated control reproduced 4,338 overlapping CSV values. Timing units are milliseconds, throughput is operations per second and memory is bytes. No before/after snapshot was substituted for an omitted peak.

E3 separately logs CPU versus GPU order differences. Each Windows return had **one query repeated four times**. On the 3050, ArxivQA binary query 465 swapped ranks 4–5. On the 4050, ArxivQA diverse-4 query 250 swapped ranks 8–9. Membership and per-ID tolerance checks passed. The frozen E3 policy records these disagreements and allows them. They are separate from the E1 result.

## Collection record

The [failure export branch](hardware/validate.py#L370-L409) keeps only status, config, failure, before, after and block for every job. The [collector](hardware/collect_4050.py) reads the named original WSL trial and exports allowlisted metadata after matching the original projected records. The [secondary checker](hardware/supplement.py) binds the two archives without modifying either. Keep both ZIPs and the original trial folder. No further action on the laptop is needed.

## Reproduction and tests

From the project root with the existing package and original returns, choose a new output directory. These commands do not execute GPU workloads.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv-gpu/bin/python -B -m hardware.audit --out audit_recheck \
  --supplement transfer/metadata-20270102T035049224205Z.zip
.venv-gpu/bin/python -B -m unittest discover -s tests
.venv-cpu/bin/python -B -m unittest discover -s tests
```

Both environments passed 89 tests, including eight [new cases](tests/test_hardware_audit.py). The metadata pathway reproduced nine original result tables byte for byte from the preserved 2050 trial. No original archive, raw trial, frozen validator or benchmark environment was modified.
