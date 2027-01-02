# Phase 7A.1 · Cross-hardware validation

[Setup and run instructions](hardware/README.md) · [Original Phase 4 workloads](experiments/suite.py) · [Research gap assessment](PHASE7A_REVIEW.md) · [Interruption log](hardware/PAUSED.md)

## RTX 2050 acceptance · 27 December 2026

**Ready for external testing.** The AC session `20261227T074629027545Z` completed 124/124 jobs from 13:16:29 to 13:42:32 IST. That is 26 minutes 3 seconds from the pilot through the last worker, excluding setup, initial file verification and export. All 367 controller samples and 248 job boundary samples showed AC. All 32 previously completed battery jobs and the interrupted job were rerun. The remaining 91 jobs ran in the same fresh session. No values from the interrupted session entered this result.

- **Environment.** Intel Core i5-11320H, 8 logical processors, 7.54 GiB reported RAM, native Linux, balanced platform profile and 55 W reported GPU limit. Python 3.12.3, PyTorch 2.9.1+cu126, CUDA build 12.6, driver 620.85.02. Highest sampled GPU temperature 55 °C and power 33.012 W. [Boundary readings](phase7a1_results/D1-conditions.csv) and [device record](phase7a1_results/devices.csv).
- **E1.** All 39,675 method-query top tens matched the prior IDs, order, scores and per-query metrics. Maximum absolute score difference was zero. [51 task and method rows](phase7a1_results/D1-E1.csv).
- **E2.** CUDA initially reported 3,716.5 MiB free of 3,792.56 MiB visible. The native probe wrote 1 and 2 GiB separately. The 3-5 GiB attempts were skipped under the headroom rule. All 99 ordinary size tests passed. Of 36 capped tests, 35 passed. The FP16 attempt with 1,044 pages at 256 MiB encountered allocator OOM. The test with 370 pages at 128 MiB passed, as did INT8 with 1,500 pages at 256 MiB. This does not bracket the FP16 maximum at a single cap. [Native](phase7a1_results/D1-native.csv) · [Search memory](phase7a1_results/D1-E2.csv) · [Caps and outcomes](phase7a1_results/D1-limits.csv).
- **E3.** All 1,280 paired CPU/GPU requests returned identical ordered top tens. The largest absolute paired score difference was 0.000003815. Live ArxivQA P95 was 162.77 ms for FP16, 117.61 for INT8 and 54.10 for 25% merging. Flickr30k P95 was 26.28 ms for FP16 and 30.77 for INT8. [Latency table](phase7a1_results/D1-E3.csv).
- **E4.** 56 page additions and 96 photo additions passed the commit and visibility checks. Throughput ranged from 1.43 to 1.47 pages/s and 66.60 to 69.62 photos/s. [Insertion table](phase7a1_results/D1-E4.csv).

### E5 · Four independent blocks

All 80 jobs passed with 1,440 queries and 320 inserts. Each mixed job grew from 128 to 133 searchable pages. Values are milliseconds. The range is the minimum and maximum of the four high-rate run P95s.

| Format | Mean solo P95 | Mean low P95 | Mean high P95 | High P95 range |
|---|---:|---:|---:|---:|
| FP16 | 172.6 | 1,506.7 | 2,268.7 | 2,211.5-2,313.1 |
| INT8 | 150.1 | 1,144.9 | 2,149.3 | 2,114.3-2,180.6 |
| Packed signs | 142.4 | 975.1 | 2,161.0 | 2,121.5-2,218.7 |
| Merge to 25% | 70.2 | 586.6 | 1,896.9 | 1,886.2-1,903.2 |

The original single-run observation that all four high-rate P95s exceeded two seconds did not hold in this repeat. Merging fell below two seconds in all four trials but still added an average 1,826.7 ms relative to solo P95. At the lower rate, INT8 and signs changed sides of the one-second threshold compared with Phase 4. Keep the historical results separate. Neither a cause for the change nor an SLA follows from these measurements.

[All 80 jobs](phase7a1_results/D1-E5.csv) · [Mode means](phase7a1_results/D1-E5_means.csv) · [Paired blocks](phase7a1_results/D1-paired.csv) · [Exploratory intervals](phase7a1_results/D1-effects.csv) · [Comparison baseline](phase7a1_results/comparison.csv)

## Handoff and validation

- Copy [Phase7A1.zip](transfer/Phase7A1.zip) and [Phase7A1.sha256](transfer/Phase7A1.sha256) together. See the [beginner instructions](hardware/README.md). Transfer size is 3,606,404,738 bytes. The archive expands to 3,633,964,413 bytes. The 66 pinned wheel downloads total about 3.64 decimal GB from publisher metadata. Plan for 25 GB free before setup and allow 30-50 minutes for the benchmark per Windows laptop.
- The [RTX 2050 return archive](transfer/bench/exports/NVIDIA-GeForce-RTX-2050-20261227T074629027545Z-validated.zip) is 6,381,378 bytes. It contains 264 entries. The transfer ZIP omits this return archive, the interrupted session and all other trial folders. The SHA-256 of the return archive is `567dc409e37a8b80e824fa0e2ab4404aac164681ef3cb92324f686fb55023da4`.
- The ZIP passed SHA-256 verification. A fresh Linux extraction matched all 3,542 allowlisted files. The extracted validator read the actual return ZIP and regenerated every comparison table byte for byte. The comparison was run with one real device and tested with two inputs in unit tests.
- Local setup was checked using the existing GPU environment. Both existing CPU and GPU Python environments passed 81 tests each. This includes checks for mismatched schedules, drift in reference rankings, power reporting, missing NVML fields, checksum failures, and archive comparison. WSL power behavior was mocked in unit tests. Neither fresh dependency installation on Windows nor execution on the RTX 3050 or RTX 4050 has been verified here. Return both actual ZIPs before making any cross-device claims.

## Review boundary

The owner approved package preparation and an RTX 2050 acceptance run. Testing on the Windows laptops and cross-device interpretation require their actual return archives. The proposed comparison concerns whole laptops. OS, CPU, memory, SSD, cooling, power limits and GPU generation can all affect elapsed time.

| Intended machine | Physical resources specified by owner | Execution path |
|---|---|---|
| RTX 2050 | 4 GB VRAM, 8 GB RAM | Pop!_OS, native Linux |
| RTX 3050 | 6 GB VRAM, 16 GB RAM | Windows host, Ubuntu 24.04 x86-64 in WSL2 |
| RTX 4050 | 6 GB VRAM, 16 GB RAM | Windows host, Ubuntu 24.04 x86-64 in WSL2 |

## Protocol frozen before the AC run

- **Inputs.** The [builder](hardware/build.py) enumerates 3,508 fixed inputs. It copies the exact Phase 2 FP16 shards and mappings, the 46 compressed Phase 3 indexes from `1798286370415812874`, both checkpoint snapshots and selected B0 and E1 references. No re-encoding of the static corpus occurs. E3-E5 still execute live inference. The E5 workers construct fresh local indexes before their timed schedules.
- **Arrival staging.** The owner-side builder verifies the original two Parquet files and exports only the 10 rendered ArxivQA pages and 32 Flickr30k images needed by the pilot and live workloads. Each sample is byte-checked against its original ID and SHA-256. Reading staged files replaces an untimed Parquet scan. Timed decoding, model calls, compression, disk commits and search use the existing code. This avoids distributing full raw galleries or requiring PyArrow on the receiving machines.
- **Isolation.** [The controller](hardware/run.py) checks input hashes, versions and measured code, confines the model cache to the package, disables hub access and starts one Linux Python process per job. Threads are fixed to four for PyTorch and one for OpenBLAS. One GPU model is resident at a time. FP32 scoring, FP16 live inference and seed 42 remain fixed. E1, E2, E3 and E4 keep their Phase 4 job order. Phase 5 Economics was a separate holdout and is outside E1-E5.
- **Power.** Each trial records before/after GPU, host and allocator snapshots. A controller samples approximately every five seconds during each job. It checks native mains in Linux and requests Windows power status via optional PowerShell interop on WSL. A detected outage invalidates the session. Unknown power state requires an operator note. Intermittent changes between samples can escape detection. The power readings are snapshots, not integrated energy.
- **Privacy.** The transfer ZIP contains only explicitly listed files. The return ZIP includes raw event rows, bounded trial metadata, device conditions, timing information, validation state, checksums and regenerated CSVs. The local logs, username, host identifiers, GPU UUID, shell environment, private library, credentials and unfiltered Hugging Face cache are excluded. Treat both ZIPs as private research artifacts. Checksums detect corruption and do not authenticate a sender.

### Workload counts and interpretation

| Stage | Processes | Acceptance criterion |
|---|---:|---|
| Pilot | 1 | INT8 trial with 16 pages, ten queries and two additions. Require measured overlap. |
| E1 | 5 | Check IDs, ordered top tens and per-query metrics against the Phase 4 reference for three 500-page tasks and both Flickr30k directions. Absolute score tolerances are 0.0001 for documents and 0.00001 for photos. Check all 39,675 method-query pairs. |
| E2 | 18 | Test the 15 document and three photo formats at the original real prefixes, streamed and resident, with three repeated resident checks against the reference. Then run two allocator-capped trials per format. |
| E3 | 10 | Three warm-ups and four passes over the same 32 seeded requests per configuration. Score the same live query on GPU and CPU in the original order. |
| E4 | 10 | Original seven eight-page batches and three 32-image batches. Check timings, IDs, growth, commit order and visibility. |
| E5 | 80 | Four fresh process blocks, each with four formats and five modes. Verify arrival schedules, counts, FIFO timings, snapshot bounds and final versions. |

**GPU budgets.** Separate three quantities. First, record the driver-visible total and free memory. The pilot attempts to allocate and write 1 to 5 GiB buffers separately in ascending order, skipping any step that would leave less than 768 MiB free. Each buffer is released before the next. This is a diagnostic of accessible CUDA allocations, particularly under WSL virtualization. It does not prove physical residency or an absolute maximum.

Second, preserve the original E2 candidate payload limits of 8 and 64 MiB for documents and 64 and 512 KiB for photos. Third, enforce 128 and 256 MiB ceilings on the PyTorch caching allocator for extra resident-search trials. Each trial selects the largest real prefix whose payload leaves 48 MiB within the cap. The reserved allowance is fixed before observing the outcome. It does not guarantee success. Report any allocator OOM at the attempted prefix separately. No synthetic corpus replication or fallback to a smaller prefix. Full GPU usage also includes driver and non-PyTorch allocations. The [allocator API](https://docs.pytorch.org/docs/2.9/generated/torch.cuda.memory.set_per_process_memory_fraction.html) limits the PyTorch allocator only. The capped E2 tests run without an encoder. All live workloads use native available memory.

**E5 replication.** The [schedule](hardware/protocol.py) fixes seed 71042. Each mode receives a seeded initial ordering of FP16, INT8, packed signs and 25% merging. Rotations place each format once in each position within a mode. Mode order is shuffled per block. Each job starts from the same 128-page snapshot. The query-only and mixed jobs use 30 queries at 200 ms intervals. Inserts are five new pages at 350 or 1,200 ms intervals. The added 1,200 ms ingestion-only control gives both mixed cases a rate-matched control. Each process uses one shared encoder and separate FIFO workers with a mutex around synchronized encoding.

Compare each mixed P95 to its own block's query-only P95. Compare median insertion service against ingestion alone at the same rate. The [validator](hardware/validate.py) exports paired differences, the mean of run-level statistics, minima, maxima and exploratory 95% percentile intervals from 10,000 whole-block resamples with shared indices. A mean of four P95s differs from a pooled percentile. Four blocks are a balanced variance pilot and cannot certify stable tails or a service target. An expanded inferential study would need a prespecified precision target, a new block count based on the pilot, and independent confirmation. Keep this package fixed across devices.

**WSL2 interpretation.** Windows supplies the NVIDIA driver. The Linux CUDA runtime comes from pinned wheels. Use WSL's Linux filesystem for timed reads and durable commits. Report guest RAM separately from physical host RAM. Windows build, memory and battery properties are optional numeric fields at export. Driver telemetry and per-process usage may be unavailable. Use allocator counters as the common memory measure and keep unavailable sensor values blank. Host scheduling, virtualized storage and driver translation remain confounded with hardware. See the [NVIDIA WSL guide](https://docs.nvidia.com/cuda/wsl-user-guide/index.html) and [Microsoft filesystem guidance](https://learn.microsoft.com/en-us/windows/wsl/filesystems).
