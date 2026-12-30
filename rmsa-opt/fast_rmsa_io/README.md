# `fast_rmsa_io_v2` & `append_w2` — Lossless C++17 RNA MSA I/O & Export Suite

Lossless C++17 (`-O3 -std=c++17 -Wall -pthread`) CPU acceleration utilities developed and cryptographically verified across Phase 4 (`§86–§97`) on full-scale `AF3_c90` (`14,102,053` sequences, `18.45 Gb`, `0`-overlap soft-split target DB).

## Components

- **`fast_rmsa_io_v2.cpp`** (source SHA-256 `e780d8ca1cd405aef8c631555212dbbde30524bf6a544fa095e610db59f84e15`):
  - `build-sideidx`: Builds compact binary side-indexes (`*.chunk.binidx`, `*.chunkmap.bin`, `*.src.binidx`) for O(1) mmap lookup with zero target sequence duplication.
  - `extract-subdb-gpu`: Extracts compact hit-only sub-databases using globally sorted, gap-coalesced `pread()` I/O (`--gap-kb`).
  - `fast-offset`: Drop-in bit-exact replacement for `riboseek offsetalignment` with `--p1-prior-aln` prior-strict skip (`--p1-max-strict`), sound strict-to-wide micro-realignment reuse, and IEEE-754 `eval == 0.0` exact tie bypass.
- **`append_w2.cpp`**:
  - Prefix-preserving three-format exporter (`.a3m`, `.afa`, `.dna.afa`, `--mode dedup|all`, `--also-dna-afa`) supporting `--seq-gap-kb` / `--hdr-gap-kb` coalesced or random-access I/O (`gap=0` sets `POSIX_FADV_RANDOM`) and optional `--p1-weak / --p1-cap / --p1-rescore` tail appending.
- **`../sharded_strand_balance.py`** (SHA-256 `efd35fd320437427bd22daca0df466daa4cab32b8cbd7be9d2f0844095730445`):
  - Zero-GPU, zero-VRAM parity-preserving greedy min-load bin-packing across `RnaAlign.cpp:477`'s hardcoded `#pragma omp for schedule(dynamic, 5)` chunks. Verified **100% SHA-256 byte-exact** across `780/780` outputs and **`7.3–7.5 s` faster** than `--gpu-sw 1` overlay on 65 queries while saving `11.35 GiB` GPU VRAM.

## Build

```bash
cd rmsa-opt/fast_rmsa_io
make
```
