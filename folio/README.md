# Folio · offline semantic search

Folio is the Phase 6 Streamlit application. Start from the project root. This laptop already has the app environment and both pinned checkpoints.

```bash
.venv-app/bin/python -B -m folio
```

Open [Folio on this computer](http://127.0.0.1:8501). Stop with Ctrl+C in the launching terminal. The service binds only to IPv4 loopback. No accounts, cloud services or model downloads are used at runtime. Use a trusted single-user machine. Other local users with access to the port could interact with the same library.

## A two-minute demonstration

1. Click **Load samples** in an empty library. The four example files stay separate from your library until selected. The first model load may take several seconds. Wait for the indexing confirmation.
2. Enable **Compare with FP16** and search for “When is the rocket launch scheduled?” Open the first PDF result. Page 2 of the sample mission has the launch time. Use Previous and Next to browse the document.
3. Select **Images** and search for “an astronaut in a space suit”. Image results use SigLIP cosine. Document results use ColModernVBERT MaxSim. Higher is better within each list. Neither score is a probability. The two lists have different scales.
4. Choose **All files**. Compare INT8, packed binary, FP16 and structural reductions. Percentages are rows retained per page. Pruning, pooling and merging apply only to documents. Images stay at INT8 under these settings. A change during a search session can trigger a fresh search. FP16 by itself needs no comparison.
5. Choose **Add files** and drop or browse for PDFs and still images. Confirm **Index files**. Each successful file is committed individually. Open Library to filter by name, inspect a preview or find the stored path. Search again to include new items.
6. Open **Performance** for measured storage, build and search times and memory readings. **Unload encoder** releases the cached model. The next query reloads it. **Refresh readings** updates the current process snapshot.

The app returns up to six results per track and representation. Queries are limited to 256 characters. SigLIP retains the benchmark’s 64-token policy and displays a warning if it truncates text. Search is retrieval only. There is no OCR requirement or generated answer.

## Files, limits and privacy

- Use up to 20 files and 24 MiB per batch. Supported files are unlocked PDFs with 1–200 pages and static JPEG, PNG or WebP images up to 24 megapixels. PyMuPDF renders RGB pages at 1,440 pixels on the long edge with annotations disabled. Image orientation follows EXIF.
- The default library is `private/folio/`, already excluded by the project’s ignore rules. To keep an academic demonstration separate, use `.venv-app/bin/python -B -m folio --library private/demo --port 8502` and open [port 8502](http://127.0.0.1:8502). Use one server per library. To move or back up a library, stop the app and copy the whole directory, including all segment files and manifests.
- Each SHA-256 folder contains a copy of the original, two JPEG preview sizes, metadata and indexes. The app displays the saved local path. Browsers do not provide the original absolute path. Equal bytes under different names are duplicates. Different content with the same name is allowed. Files are stored in clear text with local filesystem permissions. Use only trusted input.
- Unfinished imports stay hidden. Normal failures clean up staging files. A forced process kill can leave a hidden `.pending-*` folder. Inspect it with the app stopped. Previously committed indexes are immutable. Changing the pinned encoder revision requires a fresh library.
- Keep free disk space beyond the originals. All representations are built so comparisons work immediately. Reported savings compare logical index file lengths, including metadata, for a single choice versus FP16. Keeping all methods, originals and previews costs more disk than FP16 alone. The app separately reports the combined index bytes. Filesystem block allocation can exceed those logical sizes.
- Scans are exhaustive. The library size affects latency. The app serializes GPU operations and holds one encoder at a time. Switching between document and image inference can dominate short queries. Choose one track to avoid repeated switches. The application does not reproduce the E5 concurrent workload.
- For memory errors use **Unload encoder**, close other GPU applications and retry with smaller files. The app checks available RAM and CUDA memory before loading a model and catches allocation failures. These checks cannot prevent a system-level process kill. If CUDA is missing, check `nvidia-smi`, device access and the activated environment. If weights are missing, complete setup below. No CPU results are substituted.
- If a file fails, check its extension, size, encryption and the message displayed. For a damaged index, restore a complete backup or reimport the originals into another library. Keep personal inputs outside the research directories.

## Installation on a fresh machine

Use Linux, Python 3.12 and the tested GPU stack described in [the Phase 1 setup](../README.md#run-on-the-laptop). If the project already has a working `.venv-gpu`, retain it. On a fresh setup run the two pinned Phase 1 probes in sequence with network access to cache the weights. Supply new output names to preserve any existing reports.

```bash
.venv-gpu/bin/python -B scripts/probe_document.py --device cuda --output results/folio-setup-document.json
.venv-gpu/bin/python -B scripts/probe_image.py --device cuda --output results/folio-setup-image.json
```

The default cache is `.cache/huggingface`. Use the same HF_HOME for setup and launch if you override it. The app does not need the research datasets. Create the app environment **only if absent**. Its local packages take precedence over a read-only import path to the tested GPU environment. The app-specific packages occupied about 445 MiB on this laptop.

```bash
python3.12 -m venv .venv-app
printf '%s\n' "$PWD/.venv-gpu/lib/python3.12/site-packages" > .venv-app/lib/python3.12/site-packages/research.pth
.venv-app/bin/python -m pip install -r requirements-phase6.txt -c folio/dependencies.lock
.venv-app/bin/python -m pip check
.venv-app/bin/python -B -m folio
```

After relocating the project, recreate the path file with the new root. The [direct requirements](../requirements-phase6.txt) and [tested app package constraints](dependencies.lock) leave both research environments intact.

## Testing

Run from the root. Stop other model workloads first. The first two commands use deterministic unit tests. The last uses the real GPU, a disposable library, offline encoder checks, all variants and an isolated PyTorch allocation limit. It writes a new report under `results/phase6/<timestamp>/validation.json`.

```bash
.venv-app/bin/python -B -m unittest -v folio.test_app
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 .venv-app/bin/python -B -m unittest discover -s tests
.venv-app/bin/python -B -m folio.validate
```

For the optional browser test use Google Chrome and Playwright 1.58.0 in an isolated test environment. Playwright is unnecessary for using Folio. The test requires the supplied Phase 5 PDF and PNG. In one terminal launch a new, empty test library.

```bash
.venv-app/bin/python -B -m folio --port 8518 --library "private/browser-$(date +%s)"
```

In another terminal at the project root run the following. The first two commands are one-time browser test setup.

```bash
python3.12 -m venv .venv-browser
.venv-browser/bin/python -m pip install playwright==1.58.0
.venv-browser/bin/python -B -m folio.browser_check --port 8518
```

The test blocks external page requests, exercises real browser uploads, search, comparisons, previews and reload, then writes `results/phase6/<timestamp>/browser.json`. Test libraries remain available to inspect. See [Phase 6 results](../PHASE6_RESULTS.md) for measured outcomes.

## Sample credits

The two original PDF examples are fictional demonstrations. The astronaut comes from the existing [NASA astronaut fixture in scikit-image](https://scikit-image.org/docs/stable/api/skimage.data.html#skimage.data.astronaut). The second image is [Tarantula Nebula, Spitzer two-color image, PIA23646](https://science.nasa.gov/photojournal/tarantula-nebula-spitzer-2-color-image/), credited to NASA/JPL-Caltech. The local JPEG comes from the installed COSMIC wallpapers package. Neither organization endorses the application.
