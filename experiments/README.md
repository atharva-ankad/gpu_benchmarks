# Running Phase 4

Use the project directory on the RTX 2050 host. The existing Python environments, cached models, [Phase 2 inputs](../README.md#repeat-the-validation-offline) and [Phase 3 indexes](../README.md#phase-3) are prerequisites. No network downloads or package changes are needed. The recorded trials use Phase 3 run `1798286370415812874`. On a fresh build set `PHASE3_RUN` to the matching numeric run ID. Source checks require the Phase 2 comparison named in the Phase 3 config.

## Replot existing data

```bash
.venv-cpu/bin/python -B -m experiments.plot --out /tmp/phase4-figures
```

This reads the five portable CSV files under `phase4_results/` and writes ten SVG figures. No raw indexes or GPU are needed for plotting. To regenerate both the CSV files and the figures from the recorded local trials, run

```bash
.venv-cpu/bin/python -B -m experiments.report --out /tmp/phase4-tables
.venv-cpu/bin/python -B -m experiments.plot --input /tmp/phase4-tables --out /tmp/phase4-figures
```

The default input to the report is [runs.json](../phase4_results/runs.json). The report checks every selected suite and rejects failed or incomplete trials. For another run, copy this manifest to a new path and replace the named suite directories, then pass `--manifest PATH` and a fresh `--out` directory. A partial manifest containing just one suite can regenerate its table.

## Rerun the experiments

Check `nvidia-smi`, `free -h`, and `df -h .` first. The recorded pilot began with 3,793 MiB available GPU memory, 4.4 GiB available host RAM and 20 GiB free disk. Allow room for local logs and temporary indexes in addition to the existing inputs. Run on an otherwise idle machine with the same power settings. Execute jobs sequentially and inspect each exit status.

```bash
.venv-gpu/bin/python -B -m experiments pilot
.venv-gpu/bin/python -B -m experiments E1
.venv-gpu/bin/python -B -m experiments E2
.venv-gpu/bin/python -B -m experiments E3
.venv-gpu/bin/python -B -m experiments E4
.venv-gpu/bin/python -B -m experiments E5
```

The [suite definitions](suite.py) fix methods, sample sizes, query schedules and input order. A recorded successful overlapping pilot is required before a suite. The controller runs each configuration in its own process and retains exit codes, including failures. The top-level suite exits nonzero if any subprocess failed. An interrupted suite can be repeated in a fresh directory. A completed worker writes `status` equal to `passed`. A `running` record without a successful exit is incomplete.

Each invocation writes to `results/phase4/<stage>-<timestamp>/`. The manifest lists configurations and exit codes in job order. Each numbered worker has a console log, a `run.json` record with software, hardware, input and measurement settings, and a `raw.jsonl` event file. Pilot records live directly under their directory. All durations use monotonic wall milliseconds. All sizes use bytes. Hardware, clock, temperature and power readings are snapshots where available.

- **E1** saves query IDs, metrics and ordered hits. The CSV uses signed B0 minus variant losses and paired percentile intervals.
- **E2** saves positional ID maps, byte offsets, measured prefixes, payload budgets and allocator, RSS and NVML readings. Prefix counts refer to available real items. The GPU buffer excludes host ID metadata and temporary scoring allocations.
- **E3** saves each request, repetition, paired rankings and synchronized component timings. Decoding is timed inside search. Do not add that duration again. CPU scoring reuses the CUDA query embedding.
- **E4** stages verified image files from the pinned Parquet sources before timing. All arrivals are offered at time zero. Compare service time and completed items per second. Batch queue delay includes prior insertions.
- **E5** logs scheduled, start and completion times relative to a shared clock. Response time includes queue delay. Service includes the encoder mutex wait. Peak queue length counts older arrivals waiting for dispatch, excluding the currently active request. Offered-window completion counts queries finished by 6,000 ms. Throughputs divide completions by elapsed time through final drain, including idle intervals. A zero count means that worker was disabled. Empty percentile fields have no observations.

Run tests offline from the project root. Saved-evidence checks require the corresponding local files.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 .venv-cpu/bin/python -B -m unittest discover -s tests -v
```
