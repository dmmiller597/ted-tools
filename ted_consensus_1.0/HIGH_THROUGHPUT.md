# High-Throughput TED Segmentation Deployment Guide

This guide summarizes the model-level and deployment-level optimizations added for high-throughput AFDB-scale segmentation (measured on an 8× NVIDIA L40S, 192-core node processing 5.0M structures in **~11–11.5 hours** across all three models).

## 1. Per-Model Speedups & Exactness

| Model | Optimizations | Measured Rate / GPU (L40S) | Agreement vs Stock TED v0.1.2 |
|---|---|---:|---|
| **Merizo** (`predict_afdb_batched.py`) | Pure-FP32 exact-masked super-batching, on-GPU `cdist` (eliminates 80 GB/chunk IPC pickling), fused FP32 SDPA, `pack_padded_sequence` GRUs, algebraic IPA, `scipy.sparse` connected components, split load/post pools. | **~31.9 PDBs/s** avg (`35.6` med) — **~20×** over stock | **400/400** exact `ndom` (100%), **395/400** exact chopping |
| **Chainsaw** (`get_predictions.py -w N --batch`) | Vectorized `greedy_V`, fast PDB parser, in-process renumbering, `ExposedArea=NO` STRIDE, split prep/decode pools with `uint8` SS IPC, exact-length GPU batching (TF32). | **~32–40 PDBs/s** avg (`37.9` med) | **100/100** exact match |
| **UniDoc** (`Run_UniDoc_from_scratch_structure_afdb.py --workers N`) | In-process Python sequence/MD5 + byte residue filtering in per-worker `/dev/shm` tempdirs + `ProcessPoolExecutor` + `ExposedArea=NO` STRIDE. | **~279 PDBs/s** on 32 CPUs | **400/400** exact match |

## 2. Drop-In Usage Inside Nextflow (`segment.sh`)

GPU batching requires the [Merizo backend from PR #21](https://github.com/sillitoe/ted-tools/pull/21) and the [Chainsaw backend from PR #19](https://github.com/sillitoe/ted-tools/pull/19) for their respective commands. Enable batching with `-b` and set the worker count with `-w <workers>`. UniDoc uses `-w` with the `TED_VERSION=latest` setup. The `TED_VERSION=1.0` backend runs serially.

```bash
# Merizo (1 GPU, 10 CPU workers)
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  bash ted_consensus_1.0/scripts/segment.sh -i ./filtered_pdbs -m merizo -o ./output -w 10 -b

# Chainsaw (1 GPU, 24 CPU workers)
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  bash ted_consensus_1.0/scripts/segment.sh -i ./filtered_pdbs -m chainsaw -o ./output -w 24 -b

# UniDoc (CPU-only, 32 workers, runs after Merizo)
bash ted_consensus_1.0/scripts/segment.sh -i ./filtered_pdbs -m unidoc -o ./output -c ./output/chopping_merizo.txt -w 32
```

**Recommended Nextflow settings for a multi-GPU node (e.g. 8× L40S):**
1. Increase chunk size to **25,000–100,000 PDBs** to amortize startup and maximize length-sorted GPU batching.
2. Stage unzipped chunks in `/dev/shm` (capped via `maxForks`) rather than network/SAN `work/` directories.
3. Split GPU queues **50/50** (`maxForks = 4` for Merizo with `cpus = 10`, `maxForks = 4` for Chainsaw with `cpus = 24`) and run UniDoc in a separate CPU-only queue (`cpus = 32`), with `OMP_NUM_THREADS=1` and `MKL_NUM_THREADS=1`.

## 3. Standalone Multi-GPU Batch Runner (`run_batch_multigpu.py`)

To process a directory of 100k-PDB `.zip` chunks directly across all GPUs on a node, use the following command. Include `--batch` once both GPU batching backends are installed.

```bash
python ted_consensus_1.0/scripts/run_batch_multigpu.py \
  --zip-dir /path/to/chunk_zips \
  --out-dir /path/to/results \
  --stage-root /dev/shm/ted_stage \
  --gpus 0,1,2,3,4,5,6,7 \
  --max-staged 10
```

- Schedules **largest zips first** (prevents heavy long-protein chunks from landing in the tail).
- Automatically **work-steals** once either the Merizo or Chainsaw queue drains.
- Resumes from completed per-chunk TSVs and stages archives afresh when their results are incomplete.
- Exits with an error if any chunk fails. Once all chunks succeed, atomically publishes each final `domain_assignments.{merizo,chainsaw,unidoc}.tsv`.
