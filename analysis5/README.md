# Reproduce Phase 5

Run from the project root. The [report](../PHASE5_RESULTS.md) distinguishes original Phase 4 results from the additional experiment. [Run selection](../phase5_results/run.json) records the source suites. No model or CUDA installation changes are required in this workspace.

## Redraw from the CSV files

These commands require PHASE3_STORAGE.csv and the Phase 4 and 5 CSV files only. They use the existing system Python with NumPy 1.26.4 and Matplotlib 3.6.3. Matplotlib runs headless. PDF and SVG figures retain text, and PNGs use 320 dpi.

```bash
MPLCONFIGDIR=/tmp/mpl5 python3 -B -m analysis5.figures
MPLCONFIGDIR=/tmp/mpl5 python3 -B -m analysis5.tables
```

## Recompute from saved events

These commands use local raw data under the ignored results directory. They require no model or network. The raw Phase 4 files must have their recorded paths. See the [experiment guide](../experiments/README.md). The Phase 5 checksums also cover the interrupted attempt, the additional benchmark manifests, the encoder record and the selected run. Verify them before regenerating files. The [local raw archive](../results/phase5/phase5-records-1798289738316587823.zip) contains both validation attempts and the encoding record. Benchmark data and the store manifests remain local under artifacts.

```bash
sha256sum -c --quiet phase4_results/checksums.sha256
sha256sum -c --quiet phase5_results/checksums.sha256
python3 -B -m analysis5.analyze --run 1798289738316587823
.venv-cpu/bin/python -B -m unittest discover -s tests
.venv-gpu/bin/python -B -m unittest discover -s tests
```

The analyzer recomputes paired query differences and latency components from event logs. It uses Phase 3 file accounting and the Phase 4 CSVs for hardware measurements, percentiles and secondary quality metrics. Lower cost and higher score are better. Exact ties stay on the frontier. The file selector uses unrounded bytes and six recorded fractions rounded down to whole bytes. The separate CUDA sweep uses distinct observed allocation levels, including scratch space. Both rank methods by original task scores before consulting target judgments. An oracle uses target labels only for retrospective evaluation. No procedure estimates physical VRAM capacity.

## Repeat the additional experiment

Use the existing GPU environment, model cache, ArxivQA Phase 2 stores and Phase 3 metadata. On a fresh workspace run the following in order. Preparation downloads the pinned test files and verifies SHA-256 digests. Encoding reuses the Phase 2 implementation with a temporary in-process catalog entry. Skip the first two steps when the verified corpus and complete CUDA stores already exist. The validation step always creates a fresh run directory.

```bash
.venv-cpu/bin/python -B -m analysis5.holdout prepare
.venv-gpu/bin/python -B -m analysis5.holdout encode
.venv-gpu/bin/python -B -m analysis5.validate
```

Allow 1 GiB disk for an initial run, 4 GiB available RAM and 2 GiB free VRAM. Reserve additional disk for repeats. Each validation keeps separate indexes and raw files. The evaluator shuffles methods with seed 42, builds one at a time, checks candidate order, scores the whole split, warms three requests, then measures one synchronized search per query. Each single-query scan uses blocks of eight pages and 256-row tiles. It checks ordered IDs and top-ten scores against the blocked E1 scorer with absolute tolerance 0.0001. The order diagnostic uses no resident encoder. It runs the same 16 ArxivQA query IDs twice per format, alternating the first device and reversing it in the second pass.

For a new run set RUN to the numeric directory name printed by validation. Use a separate output directory to retain all published files.

```bash
python3 -B -m analysis5.analyze --run "$RUN" --out "results/phase5/$RUN/analysis"
MPLCONFIGDIR=/tmp/mpl5 python3 -B -m analysis5.figures --input "results/phase5/$RUN/analysis" --out "results/phase5/$RUN/analysis/figures"
MPLCONFIGDIR=/tmp/mpl5 python3 -B -m analysis5.tables --input "results/phase5/$RUN/analysis"
```

The saved-evidence tests skip checks requiring local event logs or benchmark files if those files are absent. Repeating the timing experiment will produce new measurements. File-level provenance, exact seeded choices and ranking checks are stronger reproducibility criteria than matching wall-clock times.
