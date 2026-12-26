# Phase 6 · Folio

26 December 2026 · [Installation, demo and tests](folio/README.md) · [GPU validation](phase6_results/validation.json) · [Browser check](phase6_results/browser.json)

**Passed on the RTX 2050.** Launch from the project root with `.venv-app/bin/python -B -m folio` and open [the local application](http://127.0.0.1:8501). The default library starts empty. Use **Load samples** to populate it with two demonstration PDFs and two images.

![Folio home page on the RTX 2050](phase6_results/search.png)

## Implementation

- Streamlit provides the loopback server and session lifecycle. The [custom component](folio/workspace.js) uses local styles and inline icons. The [controller](folio/app.py) passes user text as data, with previews served as JPEGs. The app keeps the original uploads locally and displays their saved paths. It loads one frozen CUDA encoder at a time.
- [Storage and search](folio/core.py) call the existing Phase 3 LiveEncoder, Codec, Index and exact retrieval functions. MaxSim uses the document token mask and FP32 scoring over eight-page blocks with 256-row tiles. Image search uses cosine over blocks of 64. Both tracks retain FP16 query vectors. Numeric item IDs encode the source content digest and the one-based page number. The original embeddings are computed once per item.
- Each source gets an immutable directory with verified segment checksums. A new file enters the library through a same-filesystem directory rename after its full index and previews are ready. The reader chains per-file snapshots and runs a single global top-k selection per track. Appending a file never rebuilds older indexes. This adds small-file overhead compared with large shared segments.
- The default is INT8. All 15 document configurations and three image configurations are built during ingestion. Page-only methods use INT8 for the image track. Comparison reuses each query vector and shows the selected and FP16 rankings separately. The [comparison screenshot](phase6_results/comparison.png) and [performance screenshot](phase6_results/performance.png) show an earlier successful browser session. Timings differ from the subsequent automated run.

## Acceptance evidence

| Check | Observed result |
|---|---|
| RTX 2050, PyTorch 2.9.1+cu126 | GPU run `1798305362559563324` passed with Python socket connections blocked. Both checkpoints came from the local cache. |
| Persistence and retrieval | Reopened four original files containing three pages and two photos. All 18 configurations returned the expected candidate IDs. FP16 and INT8 ranked the launch schedule on page 2 and the astronaut first on their respective queries. |
| Duplicate and recovery | A renamed duplicate was rejected. A process-local 1% CUDA allocator limit exercised the memory error path. Restoring the limit allowed a fresh two-track query that ranked the nebula first. This test does not establish the physical GPU capacity. |
| Browser | Chrome test `1798306404917252939` used a separate clean library. It indexed four samples in 11.20 s, rendered both FP16 comparisons, opened a page and navigated to the preceding page. No external page requests or JavaScript errors were recorded. |
| Incremental upload | Selected the Phase 5 tables PDF, the memory figure and a duplicate astronaut. The two new files added six searchable items in 9.33 s. After reload, searching for Flickr30k search quality and candidate storage with 25% merging ranked page 5 of the uploaded tables first, MaxSim 12.5579. |
| Restart and layout | A separate server restart reopened six files. A malformed PDF produced an actionable error. Encoder unload, reload, binary comparison and a 390-pixel layout with no horizontal overflow passed. |
| Regression checks | Seven app tests and 69 existing tests passed in the app environment. Coverage includes encrypted and oversized PDFs, file type checks, low disk and RAM, corruption detection, stable IDs, duplicate handling, and rollback after an eight-page segment was written. |
| Preservation | All 5,494 pre-existing files inventoried under the research artifacts, results, published output folders and retrieval packages passed SHA-256 verification. The GPU and CPU environments were left intact. |

## What the readings mean

The four samples occupied **684,132 bytes for FP16 and 353,754 bytes for INT8**, a 48.3% reduction in logical index size. Keeping every variant for demonstration used **3,473,939 bytes** before adding original files and previews. These are file lengths at commit time. The filesystem may allocate more. The application compares candidate representations without implying that the whole demo library shrinks by the indicated fraction.

In the automated browser run the first all-files comparison took **2.81 s**, including 1.72 s switching to the document encoder and about 948 ms switching to the image encoder. Peak CUDA tensor allocation was 505.87 MiB. The first document scan took 90.24 ms with INT8 and 7.98 ms for the subsequent FP16 control. Method order, warm-up and page cache confound this one request. These figures describe the demonstration. Use the [controlled experiments](PHASE5_RESULTS.md) for performance conclusions.

In the separate GPU exercise a warm document query including both INT8 and FP16 scans took 23.64 ms with 2,429.65 MiB process RSS. The corresponding photo query took 8.22 ms with 1,853.03 MiB process RSS. Reported query time includes server-side enumeration, encoder changes, encoding and synchronized search. It excludes preview transfer and browser rendering. CUDA readings describe the PyTorch allocator. Process RAM is Linux RSS. Neither reading represents whole-system usage.

## Limits

This is a local, single-user research demonstration for trusted files. It serializes operations to bound memory and does not attempt to reproduce concurrent E5 traffic. Exact scans grow with collection size. Importing all variants costs more than building one representation. The app stores copies in clear text under an ignored private directory. It does not synchronize external edits. File, page and query limits, recovery and backup instructions are in the [guide](folio/README.md).

The review gate is open for Phase 6. Phase 7 has not started.
