# Ultra-RNA-MSA

High-performance RNA Multiple Sequence Alignment (`rMSA` / `Infernal 1.1.3` / `Infernal-GPU`) acceleration and next-generation hybrid retrieval (`Linclust-90 + Riboseek GPU + CM + RNA-LM`) benchmark suite.

## Overview & Key Results

This repository consolidates three strictly separated tracks evaluated on controlled DEV benchmarks (`1× NVIDIA H800 80GB`, `24-core AVX-512 CPU`, `500 MB` DEV database `dev_rnacentral_250mb + dev_nt_250mb`, plus full-scale `28.92M / 24.4 GB` RNAcentral/nt/Rfam GPU databases):

| Track | Scope | Speedup vs Baseline | Equivalence / Accuracy | Artifact |
|---|---|---:|---|---|
| **Track A: `rMSA opt7`** (Pure 24-core CPU) | End-to-end `rMSA` across 3 length buckets (`le300`, `b301_450`, `gt450`) | **`7.726×`** (`9,124.51 s → 1,181.00 s`) | **Strict 0-bit equivalent**: `norm 30/30`, `ECM 20/20`, final `query.afa 3/3` raw byte-identical | [`rmsa-opt/`](rmsa-opt/) |
| **Track C: `Infernal-GPU V4` (`cmcalibrate`)** | GPU-accelerated 4-mode `cmcalibrate` (5-CM DEV panel, E2b `CMRenormalize` fix) | **`5.253×`** (`1,345.59 s → 256.15 s`) | `ECMLC` max `\|Δμ\| = 0.00155 bits`, `ECMGC = 0.00350 bits`, `ALL_4MODES = 0.02579 bits` | [`infernal-gpu-opt/`](infernal-gpu-opt/) |
| **Track I: `Infernal-GPU V4` (`cmsearch`)** | GPU `cmsearch` (`20 CM × 2 Mb` DEV panel) | **`3.525×`** (`585.85 s → 166.20 s`) | **100% SHA-256 byte-identical** `hits.tbl` & `refined_hits.tsv` vs CPU A0 | [`infernal-gpu-opt/`](infernal-gpu-opt/) |
| **Track B: Next-Gen `Linclust90 + Riboseek GPU → qcmsearch`** | 90%-clustered DB (`-c 0.8 --cov-mode 0`) + GPU prefilter + CM refinement on `r_gt450_01` (`504 nt`) | **`227.7×` vs A1** (`30.46 s`, default) / **`124.5×` vs A1** (`55.70 s`, loose) | `fastNf` recovered **`4.5×–7.0×`** (`4.28 → 19.13 / 30.11` vs `opt7 39.70`); **`Protenix` profile cosine `0.9833 / 0.9887`** | [`reports/data/cluster90_hybrid_eval.json`](reports/data/cluster90_hybrid_eval.json) |

---

## Highlights by Track

### 1. Track A — Strictly-Equivalent `rMSA opt7` (`7.726×`, Pure 24-core CPU)
Located in [`rmsa-opt/`](rmsa-opt/):
- **AVX-512 & algorithmic parity optimizations over Infernal 1.1.3** ([`rmsa-opt/infernal-1.1.3-patches/`](rmsa-opt/infernal-1.1.3-patches/)):
  - 16-lane AVX-512 `cmcalibrate` (`cm_calib_x16.inc`) and vectorized `qcmsearch` DP/P7 kernels (`qcm_avx512.h`, `cm_dpsearch.c`, `cp9_dp.c`, `generic_fwdback.c`).
  - **E2 Hardened Within-Query `cmcalibrate` Pure-CM Dedup Cache** (`cm_calib_cache.inc`, verified by `15/15` adversarial tests in [`rmsa-opt/tests/test_e2_cmcalib_cache.py`](rmsa-opt/tests/test_e2_cmcalib_cache.py)): hashes the post-`cm_Configure` canonical CM read-set (excluding `NSEQ/EFFN/CKSUM/EFP7GF/fp7`) with atomic temp+rename and trailing SHA-256 integrity; cuts `r_b301_450_01` Stage-B `b0` calibration from `~63 s` to **`0.07 s`** while preserving `b0`'s own `NSEQ/CKSUM/fp7`.
  - Cross-stage `qcmsearch` cache (`qcm_cache.inc`), bit-packed `fastNf_fast.cpp`, `hhfilter_fast.cpp`, `trimBlastN_fast.cpp`, staged `blastn_staged.py`, and pre-indexed `rfam_map_index.py` / `rfam_rank_lookup.py`.
  - Retains native `cd-hit-est v4.8.1` by default for strict byte-for-byte parity.

### 2. Track C & I — `Infernal-GPU V4` (`5.253×` GPU `cmcalibrate`, `3.525×` SHA-Exact GPU `cmsearch`)
Located in [`infernal-gpu-opt/`](infernal-gpu-opt/):
- Custom CUDA wavefront / fused / warp-CYK / SIMT32 kernels (`src/m5_fused_kernel.cu`, `src/m7_wavefront_kernel.cu`, `src/m8_warp_cyk_kernel.cu`, `src/simt32_kernel.cu`).
- **E2b `CMRenormalize` Parser Fix** (`src/cm_file_parser.h`): reproduces Infernal's `ascii2prob → CMRenormalize → cm_localize → sreLOG2` chain on GPU, slashing `ECMLC` max `|Δμ|` by **`3.4×`** (`0.00525 → 0.00155 bits`) and `ECMGC` by **`9.3×`** (`0.03253 → 0.00350 bits`) while keeping `Target I` 100% SHA-256 exact.

### 3. Track B — Next-Gen `rMSA-Next` Empirical Findings (`Riboseek GPU`, `Linclust-90`, `RiNALMo 650M`, `RibonanzaNet2`)
Full quantitative report in [`reports/TECHNICAL_REPORT.md`](reports/TECHNICAL_REPORT.md):
- **Why `Linclust-90` (`--min-seq-id 0.9 -c 0.8 --cov-mode 0`) is critical for `Riboseek GPU`**:
  - On unclustered 500 MB DEV DB, `98–100%` identical 16S clones saturated `--max-seqs 5000`, collapsing `r_gt450_01` `fastNf` from `39.70` to **`4.28`** (`Protenix` profile cosine `0.9014`).
  - Clustering at `90%` (`526,423 → 323,818` reps, `61.5%`) raised `r_gt450_01` hybrid `fastNf` **`4.5×–7.0×`** to **`19.13` (`30.46 s`, `227.7×` vs A1, `Protenix cos = 0.9833`)** and **`30.11` (`55.70 s`, `124.5×` vs A1, `Protenix cos = 0.9887`, `60.5%` cluster-member recall)**.
  - Full-scale `28.92M seqs / 24.4 GB` prebuilt GPU search (`rfam + nt + rnacentral`) took **`149.34 s`** for 3 queries batched (`~50 s/query`), reaching `fastNf = 43.87` on `r_gt450_01` (exceeding 500 MB `opt7`'s `39.70`).
- **Where pure dinucleotide prefiltering fails (requiring adaptive `fastNf` CM fallback)**:
  - Twilight-zone short tRNA (`r_le300_01`, `86 nt`): `3.9%` (`default`) to `15.9%` (`loose`, `Nf = 37.44`, `Protenix cos = 0.9281`) cluster-member recall vs CM `Nf = 244.8`.
  - Orphan RNA (`r_b301_450_01`, `358 nt`): `0%` (`default`, even across `28.92M` seqs) to `6.5%` (`loose`, where `qcmsearch` filtered out `40/44` false positives). Detecting `fastNf < 16` in `~6.9 s` triggers automatic CM fallback with **0% recall loss**.
- **Why raw RNA-LM (`RNA-FM` / `RiNALMo 650M`) vector databases fail for full-DB search**:
  - `RiNALMo Giga 650M` (BF16 on H800) needs **`244–1,077 GPU-hours`** to encode `RNAcentral` (`41.3 Gbp`).
  - While local Smith-Waterman over `RiNALMo` tokens beats 5-mers on clean short twilight-zone tRNAs (`AUROC 0.7976 vs 0.7320`), embedding an `86 nt` domain inside a real `1,500 nt` transcript **collapses ALL `RiNALMo` retrieval methods to random coin-flip (`AUROC 0.504–0.526`)** due to bidirectional global attention context contamination.
- **Where RNA-LMs DO shine (`RibonanzaNet2` secondary-structure prior)**:
  - `RibonanzaNet2` vs `RNAfold` paired/unpaired reactivity AUROC is `0.808` (`r_le300_01`) and `0.762` (`r_gt450_01`), but plunges to **`0.636`** on orphan `r_b301_450_01` — directly diagnosing poor single-sequence `RNAfold` MFE seeding for `cmbuild`.

---

## Repository Structure

```text
Ultra-RNA-MSA/
├── README.md
├── rmsa-opt/                                  # Track A: Strict 0-bit equivalent rMSA opt7 (7.726x CPU)
│   ├── rMSA.pl
│   ├── blastn_staged.py
│   ├── rfam_map_index.py
│   ├── rfam_rank_lookup.py
│   ├── fastNf_fast.cpp / hhfilter_fast.cpp / trimBlastN_fast.cpp / cdhit_est_c1_fast.cpp
│   ├── infernal-1.1.3-patches/                # Unified patch + full modified/added C/H/INC sources
│   └── tests/test_e2_cmcalib_cache.py         # 15-case adversarial unit & security test suite
├── infernal-gpu-opt/                          # Track C & I: Infernal-GPU V4 (CUDA kernels + E2b fix)
├── benchmarks/
│   ├── p01/                                   # Deterministic runner, comparator, panel manifests
│   └── nextgen/                               # Linclust90 + Riboseek GPU + qcmsearch + Protenix scripts
└── reports/
    ├── TECHNICAL_REPORT.md                    # Complete consolidated technical report (ZH/EN)
    ├── H800_Infernal_rMSA_5x_Plan.md          # Architecture & optimization plan
    ├── TASK_LOG_dev_audit.md                  # Peer-reviewed engineering audit log (§1–§32)
    └── data/                                  # Raw JSON benchmark results & SHA-256 manifests
```

## Quick Reference: Building & Testing

1. **Patch & build `Infernal 1.1.3` (`qcmsearch` & `cmcalibrate` with AVX-512 + E2 cache)**:
   Apply `rmsa-opt/infernal-1.1.3-patches/infernal_1.1.3_opt7.patch` on upstream Infernal 1.1.3 and compile with `-O3 -march=native -mavx512f -mavx512bw -mavx512vl` (or copy the pre-patched files from `rmsa-opt/infernal-1.1.3-patches/src/`).
2. **Run the 15-case E2 `cmcalibrate` dedup cache adversarial test suite**:
   ```bash
   python3 rmsa-opt/tests/test_e2_cmcalib_cache.py
   ```
3. **Build `Infernal-GPU V4`**:
   See [`infernal-gpu-opt/CMakeLists.txt`](infernal-gpu-opt/CMakeLists.txt) and [`infernal-gpu-opt/README.md`](infernal-gpu-opt/README.md).
