# Phase 1 · Local encoder feasibility

**Phase 1 passed on the RTX 2050 on 26 December 2026.** Both laptop-terminal
runs used FP16 inference in separate processes with Python 3.12.3, PyTorch
2.9.1+cu126 and NVIDIA driver 620.85.02. CUDA reported 3,792.6 MiB of VRAM.
The Pop!_OS 24.04 laptop has an i5-11320H and 7.5 GiB RAM.

See the [PRD](PRD.md) for the requirements and the [implementation plan](IMPLEMENTATION_PLAN.md#current-progress) for progress. Raw JSON reports stay in the local `results/` directory because they can contain machine-specific paths.

| Encoder | Item encoding | Query encoding | Scoring | Peak allocated / reserved | Largest NVML process snapshot | Peak host RSS |
|---|---:|---:|---:|---:|---:|---:|
| ColModernVBERT | 867.11 ms timetable, 831.43 ms recipe | 11.70 ms | 0.122 ms | 962.7 / 1,064 MiB | 1,164 MiB | 2,338 MiB |
| SigLIP | 11.73 ms | 5.75 ms for two captions | 0.280 ms | 415.2 / 434 MiB | 534 MiB | 2,056 MiB |

All valid vectors were finite and nonzero. Each page produced 1,149 × 128 values
(294,144 bytes) and the query produced 21 × 128 (5,376 bytes). MaxSim matched
the reference exactly for both pages, ranking the timetable above the recipe
(14.6190 vs 5.1037). SigLIP produced one 768-dimensional vector per image or
caption (1,536 bytes each). The astronaut caption beat the fruit caption
(0.11938 vs −0.02965). The largest absolute difference from the reference was
below 0.000042. These are single samples for the fixtures only.

## CPU checks

Both offline FP32 CPU runs passed with four PyTorch threads. Six unit tests and
`pip check` passed. These single samples include other host activity.

| Report in `results/` | Item encoding | Query encoding | Scoring | Peak host RSS | Match / distractor |
|---|---:|---:|---:|---:|---:|
| `document-offline-cpu.json` | 16,506 ms timetable, 18,488 ms recipe | 72.03 ms | 0.104 ms | 2,107 MiB | 14.6265 / 5.1053 |
| `image-offline-cpu.json` | 152.31 ms | 91.99 ms for two captions | 0.031 ms | 1,109 MiB | 0.11935 / −0.02966 |

## Run on the laptop

The existing `.venv-gpu` has PyTorch 2.9.1+cu126 and passed `pip check`, six unit tests,
and both offline import and cache checks. Earlier sandbox attempts detected zero
CUDA devices. The successful runs above came from the laptop terminal.
To repeat offline without overwriting the original GPU reports, run

```bash
nvidia-smi
HF_HUB_OFFLINE=1 .venv-gpu/bin/python scripts/probe_document.py --device cuda --output results/document-repeat.json
HF_HUB_OFFLINE=1 .venv-gpu/bin/python scripts/probe_image.py --device cuda --output results/image-repeat.json
```

### Fresh environment only

Use a normal Linux terminal in this directory. Confirm `nvidia-smi` lists the RTX 2050
before proceeding. The [PyTorch 2.9.1 wheel pair](https://pytorch.org/get-started/previous-versions/#v291)
uses the CUDA 12.6 runtime inside the virtual environment.
[NVIDIA documents backward compatibility](https://docs.nvidia.com/deploy/cuda-compatibility/latest/minor-version-compatibility.html)
for newer drivers. The pinned models use safetensors and the project-local
`.cache/huggingface` by default. A first run without that cache needs network access.

```bash
nvidia-smi
python3.12 -m venv .venv-gpu
source .venv-gpu/bin/activate
python -m pip install --index-url https://download.pytorch.org/whl/cu126 torch==2.9.1+cu126 torchvision==0.24.1+cu126
python -m pip install -r requirements.txt
python -m pip check
python -m unittest discover -s tests -v
python scripts/probe_document.py --device cuda
python scripts/probe_image.py --device cuda
```

Run sequentially. Each command exits before the next model loads. Inspect
`results/probe_document-cuda.json` and `results/probe_image-cuda.json`.
Both must identify the RTX 2050, report `status: passed` and `gpu_validated: true`.
Missing NVML data means incomplete validation. Failures return nonzero.
Use `--output PATH` to preserve additional runs. Set `HF_HUB_OFFLINE=1` for cached runs.
For CPU checks use a separate environment, replacing `cu126` with `cpu` in the wheel command
and passing `--device cpu` to each probe. The existing `.venv-cpu` is ready for those checks.

## What the probes measure

- [ColModernVBERT merged](https://huggingface.co/ModernVBERT/colmodernvbert-merged)
  uses the card's Sentence Transformers API. Each generated page and query is encoded
  separately. The final scoring mask selects rows before MaxSim. Both scores must match
  `model.similarity` and the timetable must beat the cake recipe. The backbone loader reports
  two unused `custom_text_proj` tensors. Both matched the checkpoint's separate `1_Dense`
  projection exactly in local inspection.
- [SigLIP Base/16](https://huggingface.co/google/siglip-base-patch16-224) uses one
  [public-domain NASA photo](https://scikit-image.org/docs/stable/api/skimage.data.html#skimage.data.astronaut)
  and two captions padded to 64 positions. The processor supplies no attention mask.
  Transformers warns about default BOS/EOS IDs in the model config. The probe checks
  the actual token IDs and compares cosine scores with the model's logits after undoing
  scale and bias. The astronaut caption must beat the fruit caption.
- Inference uses FP16 on CUDA or FP32 on CPU. Scoring uses FP32. Each encoding and
  score gets one warm-up and one wall-clock sample including preprocessing and transfer
  for encodings. CUDA synchronizes before and after timing. Load excludes downloads.
  Reference checks are separate. Embedding bytes count tensor payload only. CUDA peaks
  include resident allocations and cached reserves. NVML process/device usage and host
  RSS are snapshots. Peak RSS covers the process lifetime. JSON includes package versions,
  model revisions, warnings and measurements. These tiny checks establish feasibility only.
