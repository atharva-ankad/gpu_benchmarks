# Reproducing the cross-hardware comparison

[Findings and readiness](ANALYSIS.md) · [Seven-page figure collection](Cross_hardware_figures.pdf)

All new calculations use only the clean Phase 7A.1 sessions. Original results and the strict validator remain frozen. The archive-derived tables contain a system field and an evidence field on every row. The 4050 stays secondary regardless of stage. The internal review ZIP contains figures, scripts and derived data only. No credentials, models, raw trials, Windows user paths or environment directories are needed to redraw the figures.

## Trace the values

- [systems](tables/systems.csv) gives return hashes, the supplemental hash, telemetry, execution path and E1 consistency. [accuracy](tables/accuracy.csv) has per-task scores. [documents](tables/documents.csv) and [images](tables/images.csv) join quality to E2 full-prefix storage and memory. Structural suffixes 2, 4 and 8 mean half, quarter and eighth retention, rounded up.
- [E2](tables/E2.csv) has regular prefixes, [limits](tables/limits.csv) has allocator-capped trials and [native](tables/native.csv) has separate buffer probes. Blank fields denote unavailable or inapplicable measurements. Binary refers to packed signs.
- [E3](tables/E3.csv) and [E4](tables/E4.csv) preserve original run summaries. [components](tables/components.csv) uses arithmetic means of raw request timings. GPU-path decoding is timed on the host within scoring. [live_vs_fp16](tables/live_vs_fp16.csv) reports 100 × (format / FP16 − 1) within each system and task.
- [E5](tables/E5.csv) has one row per process. Query only, low and high mixed modes use the same 200 ms query schedule. Low and high insert spacing is 1,200 and 350 ms. The matching insertion-only modes are ingest_low and ingest. [paired](tables/paired.csv) compares mixed against solo within block. [concurrency](tables/concurrency.csv) includes means, extrema, changes and the protocol's exploratory whole-block intervals (seed 71042, 10,000 resamples). [blocks_vs_fp16](tables/blocks_vs_fp16.csv) instead subtracts same-mode, same-block FP16. Keep both contrasts distinct.
- Units are ms, bytes and operations/s unless a column specifies a different unit. MiB is 2²⁰ bytes and GiB is 2³⁰. An interval for the change between run P95s is different from an interval for a pooled percentile. No system-level averages mix the two evidence classes.

## Rebuild from source archives

Use the research workspace with the original transfer directory, validated package, failed ZIP, metadata supplement and earlier audit. See the project files PHASE7A1_AUDIT.md, hardware/audit.py and hardware/supplement.py for the retrospective test. The Phase 5 paired intervals cited in the analysis come from phase5_results/paired.csv. Run from the project root using a fresh destination. The commands below verify the unmodified benchmark archives offline. They do not run new GPU jobs.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv-gpu/bin/python -B -m cross7.analyze cross_hardware/recheck
for f in cross_hardware/recheck/*.csv; do cmp "$f" "cross_hardware/tables/$(basename "$f")" || exit 1; done
.venv-gpu/bin/python -B -m unittest discover -s tests
.venv-cpu/bin/python -B -m unittest discover -s tests
```

The analysis calls the original packaged checker on both validated returns, repeats the separate audit for the joined return and checks its summary against the saved audit. The full workspace is necessary for this step. The original workload version, code hashes and frozen candidate data are verified before aggregation.

## Redraw from the review ZIP or the project root

Keep cross7/ and cross_hardware/ together. Use a working copy since these commands regenerate the comparison files. The chart script uses the existing system Python with Matplotlib 3.6.3 and NumPy 1.26.4. The PDF assembly uses ReportLab 4.4.10, pypdf 6.21.4 and the DejaVu Sans fonts in /usr/share/fonts/truetype/dejavu. Set PDF_PYTHON to an interpreter with those packages. The local run used the bundled document runtime. No dependency was installed.

```bash
python3 -B -m cross7.contrasts
MPLCONFIGDIR=/tmp/cross7-mpl python3 -B -m cross7.plots
PDF_PYTHON="$HOME/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/bin/python3"
"$PDF_PYTHON" -B -m cross7.atlas
```

The six figures are supplied as vector PDFs with embedded type, editable text SVGs and 400 dpi PNGs. In the portable review ZIP, verify the manifest with `sha256sum -c SHA256SUMS` from the extracted root before rebuilding. The plotting scripts use only the CSVs for contrasts, figures and PDF assembly. Workspace tests and archive regeneration additionally require the original project.

The initial validation, controlled OOM, omitted telemetry and supplemental recovery are retained. This material is an internal analysis for review. No manuscript or submission is included.
