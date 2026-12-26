# Phase 2 results · Uncompressed retrieval

**Validated 26 December 2026.** The RTX 2050 and CPU returned identical ordered top tens and identical metrics for all 7,445 queries across five retrieval tasks. The CPU scored the same FP16 vectors produced by the GPU. Both used FP32 scoring. This isolates scoring differences from encoding differences.

## Document retrieval

Each [ViDoRe v1 ArxivQA](https://huggingface.co/datasets/vidore/arxivqa_test_subsampled_beir), [InfoVQA](https://huggingface.co/datasets/vidore/infovqa_test_subsampled_beir) and [DocVQA](https://huggingface.co/datasets/vidore/docvqa_test_subsampled_beir) BEIR test split has 500 pages and 500 relevance judgments. The three runs searched 722,500 query–page pairs. The first full ArxivQA comparison passed before the other datasets were downloaded.

| Split | Queries | Multiple positives | nDCG@5 | Recall@1 | Recall@5 | MRR@10 |
|---|---:|---:|---:|---:|---:|---:|
| ArxivQA | 500 | 0 | 0.749656 | 0.668000 | 0.826000 | 0.730316 |
| InfoVQA | 494 | 3 | 0.865673 | 0.811741 | 0.908907 | 0.855099 |
| DocVQA | 451 | 22 | 0.560399 | 0.467664 | 0.640022 | 0.544369 |

Recall divides retrieved positives by all positives for each query. nDCG uses linear gains. MRR uses the first relevant rank, scoring zero if absent from the top ten. All metrics are query means. The maximum CPU–CUDA difference in retained MaxSim scores was 0.000003815. Each scorer also checked every page against unpadded FP64 MaxSim for the first three numeric query IDs per split. The 12 × 12 pilot checked every pair.

## Image retrieval

The [Flickr30k Karpathy test file](https://huggingface.co/datasets/noonamkha/flickr30k-karpathy) matched [separately sourced annotations](https://huggingface.co/datasets/nlphuji/flickr30k) for all 1,000 filenames and all five captions per image. Each direction searched five million pairs. Recall here counts a hit if any relevant candidate appears by the cutoff.

| Direction | Queries | Candidates | Recall@1 | Recall@5 | Recall@10 | MRR@10 |
|---|---:|---:|---:|---:|---:|---:|
| Caption → image | 5,000 | 1,000 | 0.746800 | 0.923000 | 0.956000 | 0.822535 |
| Image → caption | 1,000 | 5,000 | 0.891000 | 0.980000 | 0.993000 | 0.930386 |

Two distinct sentence IDs had identical text. Both remain in the evaluation. Caption 118950 tokenized to 90 positions. The tokenizer truncated it to 64 with terminal EOS. Every encoded caption passed the input shape, vocabulary and EOS checks despite the Phase 1 model configuration warnings. The maximum CPU–CUDA difference in retained cosine scores was below 0.0000002. An independent NumPy FP64 calculation matched all 6,000 ordered top tens.

## Initial timing and memory

The laptop used an RTX 2050 with 3,792.6 MiB reported VRAM, driver 620.85.02, an i5-11320H with four PyTorch threads, 7.5 GiB host RAM, Python 3.12.3 and PyTorch 2.9.1+cu126. Each encoder ran alone at batch size one. Document vectors have 128 elements and pooled image or caption vectors have 768.

| Split | Page or image encoding (s) | Text encoding (s) | FP16 stores (MiB) | Peak RSS (MiB) | CUDA peak allocated / reserved (MiB) | NVML process (MiB) |
|---|---:|---:|---:|---:|---:|---:|
| ArxivQA | 352.276 | 7.389 | 112.45 | 2,377 | 959 / 1,252 | 1,352 |
| InfoVQA | 301.262 | 7.131 | 91.45 | 3,166 | 959 / 1,206 | 1,306 |
| DocVQA | 418.647 | 5.305 | 133.07 | 2,669 | 959 / 1,252 | 1,352 |
| Flickr30k | 11.940 | 20.144 | 8.96 | 2,013 | 415 / 434 | 532 |

Encoding includes preprocessing, transfers and shard writes. Model loading and the caption length audit are separate. Store sizes include both payloads, NumPy headers and index files. Memory columns describe the encoder process. RSS is the process high-water mark. CUDA peaks come from the PyTorch allocator. NVML values are the largest post-operation process snapshots and may miss transients.

| Search task | CUDA (s) | CPU (s) | CUDA peak reserved (MiB) |
|---|---:|---:|---:|
| ArxivQA | 9.004 | 18.111 | 30 |
| InfoVQA | 8.924 | 14.733 | 28 |
| DocVQA | 7.952 | 11.444 | 26 |
| Caption → image | 0.374 | 0.340 | 24 |
| Image → caption | 0.145 | 0.236 | 56 |

Times cover one full search pass per device, including shard reads, transfers where applicable, scoring and top-ten selection. CUDA synchronized before and after timing. Reference checks, metrics and report writes were separate. The two image directions ran sequentially in the same scoring process, caption queries first. CPU finished the caption queries faster in this pass. These single observations have no warm-up, repetitions or power controls. Background data preparation overlapped some document encoding. They cannot establish a speedup, tail latency or maximum capacity.

## Local evidence

The [reproduction instructions](README.md#repeat-the-validation-offline) describe the commands and outputs. [Dataset revisions and checksums](baseline/catalog.py), [document encoder](baseline/encode.py) and [image encoder](baseline/image.py) pin the inputs and models. Each comparison identifies its CUDA and CPU run directories.

| Split | Encoder record in `artifacts/phase2/<split>/full-cuda/` | Comparison in `results/phase2/<split>/` |
|---|---|---|
| arxivqa | `encode-1798272809217981692.json` | `B0-comparison-1798273175142534934.json` |
| infovqa | `encode-1798273381442031454.json` | `B0-comparison-1798273695863175320.json` |
| docvqa | `encode-1798273748520455035.json` | `B0-comparison-1798274178802313105.json` |
| flickr30k | `encode-1798285321643618901.json` | `B0-comparison-1798285359674684358.json` |

The earlier sandbox failure remains recorded under ArxivQA. All successful GPU runs used host access. Both existing Python environments passed 33 tests without skips, including checks of every stored shard checksum, ranking coverage, per-query metrics and paired comparisons. The [evidence tests](tests/test_phase2_evidence.py) read the latest comparison per dataset.
