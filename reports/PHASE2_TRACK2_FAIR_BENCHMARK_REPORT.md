# Phase 2 Track 2: Full-Scale `AF3_c90` Fair Multi-Method Benchmark Report

**Date**: 2026-12-29 UTC  
**Verified Repository Commit**: `main@44dd412942da3e0ba76a6243a3823c6af336b333` (`17/17` unit tests PASS, `0` skips)  
**Independent Peer Audit**: Codex #1 `§51` (`STATUS: CONVERGED`, `work_codex1/s51_review.md` & `work_codex1/s51_errata.jsonl`)  
**Machine-Readable Archive**: [`reports/data/p2_track2_archived_summary.json`](data/p2_track2_archived_summary.json)

---

## Executive Verdict (Scoped & Audit-Verified)

This benchmark evaluates `Ultra-RNA-MSA` (Track B fast GPU search/export modes) head-to-head against CPU and GPU RNA MSA baselines on an **identical full-scale `AF3_c90` sequence database (`14,102,053` sequences, `19.4 GB`)** across two independent frozen panels:

1. **Benchmark I — Retrieval-60 Primary (+ 5 Exploratory)**: 60 independent Rfam families (`13,119` self-excluded, ambiguity-excluded positives from RNAcentral R25) across 8 MSA arms.
2. **Benchmark II — Held-Out-33 Post-2021 Experimental RNA 3D Folding (`Protenix-v2`, `use_template=False`)**: 33 stratified post-`2021-09-30` targets × 9 arms × 5 paired seeds (`[42, 101, 202, 303, 404]`) × 5 samples = **1,485 folds / 7,425 samples**, independently re-scored from lossless `float64` C1′ `.npy` coordinates (`max |ΔTM| < 2.45e-15`, `max |ΔlDDT30| < 1.12e-16`, `max |ΔRMSD| < 4.27e-14 Å`).

**Headline Decisions (Locked by `§51` Audit)**:
- **Pre-registered Primary Comparison (`ultra_fast_default` 1-iter vs `riboseek_direct_3iter_gpu` 3-iter)**: **DID NOT PASS** the strict non-inferiority gates on either Retrieval-60 (`ΔRec = -0.264613`, `LB95 = -0.319944`, worst `RF01219 = -0.750000`, `9.68×` batch MSA speedup) or Held-Out-33 3D folding (`ΔTop1_TM = -0.004360`, `LB95 = -0.012769` vs `-0.010` gate; `ΔlDDT30 = -0.005449`, `LB95 = -0.014730`; `ΔRMSD = -0.005479 Å`, `UB95 = +0.382179 Å` PASS; worst target `9g4r_A = -0.101920` vs `-0.10` gate; `Wilcoxon p = 0.672024`; `8.10×` batch MSA speedup). Neither strict non-inferiority nor statistically significant degradation is established.
- **Secondary Same-Iteration Systems Bridge (`ultra_fast_default` vs `riboseek_vanilla_1iter_gpu`)**: **PASSED** the numeric non-inferiority gates on both panels (`3.54×` batch-65 / `1.80×` batch-33 MSA generation speedup; Retrieval-60: `60/60` identical true-positive sets, `ΔRec = 0.000000`; Held-Out-33: `ΔTop1_TM = -0.001003`, `LB95 = -0.003303`, `ΔlDDT30 = +0.000217`, `LB95 = -0.002173`, `ΔRMSD = -0.019879 Å`, `UB95 = +0.178258 Å`, `0` drops `>0.10`). This is **not** row-by-row lossless equivalence (pre-dedup differences occur in `12/60` Retrieval-60 families and `10/33` Held-Out-33 target orderings; see §3).
- **Exploratory Fast 3-Iter (`ultra_fast_3iter` vs `riboseek_direct_3iter_gpu` on Retrieval-60)**: Passed the Retrieval-60 gate (`ΔRec = -0.000254`, `LB95 = -0.000539`, worst `RF03896 = -0.007246`, `57T/3L`), achieving `1.56×` search speedup but only `1.33×` total speedup due to a newly uncovered `fast_resdb2a3m` export bottleneck on large 3-iter results (`245.705 s` vs native `57.175 s`). No paired Held-Out-33 3D folding arm was run yet.
- **Against CPU Baselines (`qnhmmer_24c`, `blastn_24c`, `mmseqs20_cpu_24c`)**: `ultra_fast_default` achieved higher Retrieval-60 macro recall (`0.6080` vs `0.4900` `qnhmmer`, `0.4847` `blastn`, `0.3601` `mmseqs20_cpu`, though with single-family worst drops `-0.1028`, `-0.1190`, `-0.0635` below `-0.05`) and higher Held-Out-33 mean Top-1 TM (`0.3647` vs `0.3507` `qnhmmer`, `0.3515` `blastn`, `0.3229` `query_only`) with positive unadjusted one-sided 95% bootstrap lower bounds (`+0.000690`, `+0.001062`, `+0.015265`) and `0` single-target drops `>0.10`; after Holm-Bonferroni correction across all 32 directed Held-Out-33 tests, all adjusted `p = 1.0000` (min raw two-sided Wilcoxon `p = 0.171085`), so these are reported as unadjusted bootstrap intervals, not multi-arm superiority claims.
- **Track Separation**: These Track B results are accounted separately from Track A (`ultra-rmsa --mode strict`, `7.71×` CPU exact 0-bit `query.afa` parity vs legacy `rMSA.pl` on 500 MB DEV) and Track C/I (`Infernal-GPU`). Existing data do **not** support equal-quality `5×` vs 3-iter Direct, row-by-row lossless GPU equivalence, or end-to-end folding speedup claims.

---

## 1. Benchmark I — Retrieval-60 Primary (8 Arms on `AF3_c90`)

Primary evaluation is locked to `work_codex1/s47_retrieval60.json` (`60` independent Rfam families across 4 length bins `19/20/12/9`; `13,119` positives after excluding all query physical aliases and `13` ambiguous parent URS entries; `5` exploratory families separated). `R25 Cons.` is defined strictly over R25-annotated retrieved URS entries (`N/A` when 0 annotated hits are returned); unannotated ("Unknown") sequences are reported explicitly and never treated as false positives.

| Arm | Timing Regime | Batch-65 Wall (s) | Avg (s/q) | **Macro Recall-60** | TP Sum | Eval URS Sum | Phys Rows (60) | R25 Cons. | Unknown Frac | Mean `dna_fastNf` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `mmseqs20_cpu_24c` | Solo 24c CPU | 567.880 | 8.737 | 0.360134 | 3,030 | 4,951 | 8,284 | 0.9886 | 0.220 | 0.6520 |
| `blastn_24c` | Solo 24c CPU (converted DB*) | 322.809 | 4.966 | 0.484734 | 4,822 | 7,625 | 12,273 | 0.9841 | 0.200 | 0.9447 |
| `qnhmmer_24c` | Iso-12 24c + 53 @ 6×24c* | 85,894.956 (sum) | **1,001.208** (iso12) | 0.489978 | 4,184 | 8,918 | 16,280 | 0.9738 | 0.204 | 4.8230 |
| `riboseek_vanilla_1iter_gpu` | H800 monolithic 1-iter | 692.781 | 10.658 | 0.607973 | 6,593 | 13,180 | 24,808 | 0.9710 | 0.212 | 6.0779 |
| **`ultra_fast_default`** | H800 warm server (`K_srv=10k, K=5k`) | **195.796** | **3.012** | **0.607973** | **6,593** | 13,153 | 22,913 | 0.9710 | 0.212 | 5.5031 |
| **`ultra_fast_loose`** | H800 warm server (`K=10k, e=10`) | **285.464** | **4.392** | **0.745891** | **8,301** | 30,367 | 61,881 | 0.8997 | 0.315 | 9.7941 |
| `ultra_fast_3iter` (exploratory) | H800 warm server 3-iter | 1,425.208 | 21.926 | 0.872332 | 10,678 | 40,845 | 80,149 | 0.8957 | 0.323 | 12.0658 |
| `riboseek_direct_3iter_gpu` | H800 monolithic 3-iter | 1,895.811 | 29.166 | 0.872586 | 10,683 | 40,915 | 90,619 | 0.8954 | 0.323 | 15.2457 |

*\*Timing & DB disclosures*:
- Batch-65 timings cover query DB creation, search, and MSA export only (excluding persistent `gpuserver` startup `~32 s`, downstream `fastNf`, folding, and deferred `qnhmmer` reprojection). Note `K` is a prefilter candidate limit, not a final row cap (e.g., `RF01390` default exports `6,693` rows).
- `qnhmmer_24c` `1,001.208 s/q` is measured on an isolated sequential 12-query subset (3 per length bin from the 60 primary families); `85,894.956 s` sums all 65 queries across mixed 24c solo + `6×24c` concurrent runs and excludes deferred stdout pairwise reprojection. Arithmetic ratios such as `332×` (or `214×` on Held-Out-33) are cross-regime ratios, not same-condition batch speedups. Also `qnhmmer` here evaluates the tool on single-database `AF3_c90`, not the full multi-database AF3 pipeline.
- `blastn_24c` uses a `makeblastdb`-converted DB where `109` sequences were affected (`1` omitted, `108` shortened; `0` in Retrieval-60 GT).

### Length-Bin Breakdown (Retrieval-60 Macro Recall)

| Arm | `50–150 nt` (`n=19`) | `151–300 nt` (`n=20`) | `301–600 nt` (`n=12`) | `601–2,000 nt` (`n=9`) |
|---|---:|---:|---:|---:|
| `qnhmmer_24c` | 0.222598 | 0.515017 | 0.586592 | 0.869987 |
| `blastn_24c` | 0.337185 | 0.449523 | 0.485346 | 0.873656 |
| `ultra_fast_default` / `riboseek_vanilla_1iter` | 0.439887 | 0.640231 | 0.604707 | 0.895490 |
| `ultra_fast_loose` | 0.692887 | 0.765758 | 0.684506 | 0.895490 |
| `ultra_fast_3iter` | 0.837862 | 0.918997 | 0.831033 | 0.896465 |
| `riboseek_direct_3iter_gpu` | 0.838528 | 0.919127 | 0.831033 | 0.896465 |

---

## 2. Benchmark II — Held-Out-33 Post-2021 Experimental RNA 3D Folding (`Protenix-v2`)

**Panel Scope & Limitations**: 33 pre-specified post-`2021-09-30` targets (`heldout33_v2_locked.json`; `31` single-RNA entity, `23` monomeric assembly, `14` Rfam-annotated including synthetic/aptamer `9ebv_M` `RF01764` → `13` natural∩Rfam, `19` unannotated, `11` synthetic/aptamer, `7` requiring `obs_mask`, `n=4` for `>150 nt`). Templates disabled (`use_template=False`), `protenix-v2.pt` (`SHA-256: 8f931f97...`), `bf16`, `N_cycle=10`, `N_sample=5`, 5 paired seeds `[42, 101, 202, 303, 404]` (`1,485` folds / `7,425` samples). Because pre-training/distillation provenance and search-DB timestamps cannot be exhaustively proven, this panel is reported under the frozen isolation criteria of `§47/49` rather than as "absolute zero-leakage" or "33 independent natural families".

| Arm | MSA Timing (`AF3_c90`) | Consumption Folds (`dist / self / zero / qonly`) | **Top-1 TM** | **Top-1 lDDT30** | **Top-1 RMSD (Å)** | **Best-5 TM** |
|---|---:|---|---:|---:|---:|---:|
| `ultra_fast_loose` | 43.722 s (`1.325 s/q` warm) | `160 / 0 / 5 / 0` | **0.373722** | 0.478264 | 12.743477 | **0.396712** |
| `ultra_auto_frozen`* | `107.611 s` est (`3.261 s/q`)* | `160 / 0 / 5 / 0` | 0.373191 | 0.477781 | 12.673422 | 0.396574 |
| `riboseek_direct_3iter_gpu` | 517.263 s (`15.675 s/q`) | `105 / 20 / 40 / 0` | 0.369087 | **0.486094** | 11.950410 | 0.393664 |
| `riboseek_vanilla_1iter_gpu` | 115.112 s (`3.488 s/q`) | `105 / 20 / 40 / 0` | 0.365731 | 0.480428 | 11.964810 | 0.389903 |
| **`ultra_fast_default`** | **63.889 s (`1.936 s/q`)** | `105 / 20 / 40 / 0` | **0.364728** | **0.480645** | **11.944931** | **0.390661** |
| `blastn_24c` | 129.720 s (`3.931 s/q`) | `105 / 20 / 40 / 0` | 0.351492 | 0.470961 | 12.822101 | 0.377211 |
| `qnhmmer_24c` | `iso6=415.241 s/q` (sum `31,124 s`) | `95 / 20 / 50 / 0` | 0.350723 | 0.471269 | 12.691820 | 0.378231 |
| `ultra_fast_cmalign`* | `+103.803 s` refine | `80 / 0 / 85 / 0` | 0.346936 | 0.464187 | 13.065445 | 0.378769 |
| `query_only` | — | `0 / 0 / 0 / 165` | 0.322946 | 0.442138 | 14.218020 | 0.350753 |

### Pre-Registered Primary & Key Secondary Paired Comparisons (33 Targets Equal-Weight, 20,000-Draw Paired Bootstrap)

| Comparison | `ΔTop1_TM` | 1-Sided 95% LB | `ΔlDDT30` (LB95) | `ΔRMSD Å` (UB95) | W/T/L | Raw Wilcoxon `p` | Holm `p` | Drops `>0.10` | Gate |
|---|---:|---:|---:|---:|---|---:|---:|---|---|
| **`ultra_fast_default − riboseek_direct_3iter_gpu` (PRIMARY)** | **-0.004360** | **-0.012769** | -0.005449 (-0.014730) | -0.005479 (+0.382179) | 17/0/16 | 0.672024 | 1.0000 | `9g4r_A` (-0.101920) | **FAIL** |
| `ultra_fast_default − riboseek_vanilla_1iter_gpu` (System Bridge) | -0.001003 | **-0.003303** | +0.000217 (-0.002173) | -0.019879 (+0.178258) | 13/0/20 | 0.2641 | 1.0000 | none | **PASS** (numeric) |
| `ultra_fast_default − qnhmmer_24c` | +0.014005 | +0.000690* | +0.009376 | -0.746889 | 17/0/16 | 0.3483 | 1.0000 | none | Unadj. boot* |
| `ultra_fast_default − blastn_24c` | +0.013236 | +0.001062* | +0.009684 | -0.877170 | 21/0/12 | 0.1768 | 1.0000 | none | Unadj. boot* |
| `ultra_fast_default − query_only` | +0.041782 | +0.015265* | +0.038507 | -2.273089 | 18/0/15 | 0.1711 | 1.0000 | none | Unadj. boot* |
| `ultra_fast_loose − ultra_fast_default` | +0.008994 | -0.014375 | -0.002381 | +0.798548 (+2.069247) | 15/0/18 | 0.6720 | 1.0000 | `7eog_A` (-0.134072) | — |

### Four Architectural Findings Governing Next-Phase Design

1. **Short-RNA Losses Must Be Diagnosed Separately**: Only three targets dropped `>0.04` between `ultra_fast_default` and `riboseek_direct_3iter_gpu` (`9g4r_A` 47 nt `-0.101920` and `9g4q_B` 52 nt `-0.072311`, both negative on all 5 seeds with lower `Nf`; `22mz_A` 76 nt `-0.051986` where default already had `Nf=3.98761` and seed `202` alone was `-0.324815`). Thus `22mz_A` cannot be lumped purely under "sparsity" without depth/order ablations. On `>150 nt` (`n=4` exploratory), default scored `0.327852` vs 3-iter `0.316500`.
2. **Routing Gain Is Unidentifiable on Held-Out-33 (Identical-Input Rerun Jitter Quantified)**: `ultra_auto_frozen` triggered `loose` on `33/33` targets (`32` selected loose, `8its_A` kept default where both were query-only), making all `33/33` A3Ms **byte-identical** to `ultra_fast_loose`, with `165/165` identical pre-forward feature digests and recycle traces. Yet `0/165` coordinate `.npy` SHAs matched, `48/165` Top-1 indices shifted, and job-level `mean |ΔTM| = 0.006408` (max `0.058687`). Hence `0.373191` vs `0.373722` falls inside Protenix-v2 `bf16` rerun variance; no routing gain is claimed on this panel, and honest online cascade cost requires `default + loose` (`~107.611 s`) plus selection/publish overhead.
3. **`ultra_fast_loose` Overall Rank Depends on One Target (`8k7w_A`)**: Across all 33 targets, `loose − default = +0.008994` (`15W/18L`, median `-0.002209`, `ΔRMSD = +0.799 Å`). On `8k7w_A` (49 nt Broccoli aptamer), all `e≤1e-3` arms got 0 hits (`TM=0.150, RMSD=18.94 Å`) while `loose` retrieved two high-identity candidates (`E=0.1748` and `E=9.992`; not independently proven biological homologs) lifting it to `TM=0.648, RMSD=1.53 Å`. On `7eog_A`, `loose` dropped `-0.134072`. In post-hoc leave-one-out excluding `8k7w_A`, `loose − default` shifts to **`-0.006297`** (`loose − Direct = -0.010886`, `auto − default = -0.006156`). Formal results retain all 33 targets, and unfiltered `loose` should **not** replace `default` on a single-target rescue.
4. **`ultra_fast_cmalign` Is a Composite Refinement Negative Ablation**: It combines 20 nt flank extension, 15-bit Infernal filtering, dedup, and long-RNA parameter changes (`run_heldout3d_benchmark.py:383-396`), losing all non-query hits on `9/25` default-hit targets (`4` originally self-copy-only, `5` originally distinct homologs) and scoring `0.346936`. Because candidate membership/depth changed simultaneously, the drop cannot be attributed solely to CM alignment.

---

## 3. Equivalence Boundaries, Recovery Ledger & Archival Errata (`§51`)

- **Pre-dedup Gap Between Split-DB `gpuserver` and Monolithic `targetDB_gpu`**: On Retrieval-60, `ultra_fast_default` and `riboseek_vanilla_1iter_gpu` match `60/60` on true-positive sets (`6,593` TPs), `56/60` on all evaluable URS sets, `48/60` on parent-key + coordinate + CIGAR multisets (`24,718` vs `24,808` raw intervals), and `44/60` on `dna_fastNf`. On Held-Out-33, raw intervals match `33/33` (`1,378/1,378`), exported sequence multisets match `30/33`, row order matches `23/33`, and input feature digests match `115/165`. Across all 5 `fast` arms (`221,550` raw intervals, `201,882` exported rows including `70,545` reverse-strand), independent parent-DB replay matched `fast_resdb2a3m` output with **0 errors**.
- **Subnormal E-values (`b3607f5`)**: `22` non-zero IEEE-754 subnormal E-values occurred in each Retrieval-65 `fast` arm (including `qkey=57` `3.660E-315`); strict `std::strtod` allows underflow to `0.0` while rejecting overflow/NaN/Inf/garbage (values underflowing to `0.0` lose relative tie order).
- **Native DB `RF02546` Note**: On Retrieval-65 Riboseek native arms, `64/65` (`60/60` primary) match verbatim; only exploratory `RF02546__URS000020181E` maps query `NNNNN` (pos 53–57) to `XXXXX` in `result2msa`. Held-Out-33 native arms (`33/33`) and Retrieval-65 `mmseqs20_cpu_24c` (`65/65`) passed `s49_native.py` cleanly.
- **`qnhmmer` Exact Reprojection & Preserved Errata (`s51_errata.jsonl`)**:
  - Target membership up to the `5,000` cap verified `98/98` (`33` Held-Out + `65` Retrieval; `793` and `19,514` rows).
  - Original `retrieval_65_results/qnhmmer_24c/arm_timing.json` (and embedded `timing.per_query_timings`) is preserved verbatim and retains `22` stale `retained_rows` entries (`20` primary; sum `13,394` vs actual final `.a3m/.afa` sum `19,514`). All Retrieval-60 metrics were computed directly from the final repaired files and independently verified exact.
  - One non-URS reverse-strand alignment endpoint shifted by 1 nt on Retrieval-65 (`RF01390__URS0000C0C21D` / `XR_004469813.1`: full `.tbl` `12703→12496` vs reprojected `12703→12497`, `207` non-gap bases; `0` shifts on Held-Out-33). Lossless claim for reprojection is bounded to target set and projected width, not full-DB internal column trace.
- **Exact Coordinate Values Superseding `s50_recovery_and_disclosures.json`**: Five rounded values in `s50_recovery_and_disclosures.json` are superseded by the coordinate-verified values in `heldout33_benchmark_summary.json` and this report (`ΔTM=-0.004360, LB95=-0.012769, ΔlDDT30=-0.005449, ΔRMSD=-0.005479 Å, p=0.672024`).
- **GPU Lease & Execution Accounting**: All GPU runs executed under `shared_gpu_lease.py` (`rc=0`, `restored=True`; final parallel-5 folding run ended with `12,864 MiB`, subsequent check `12,982 MiB`). Folding spanned single-stream (paused due to 24c cgroup contention) to 5-way parallel workers, so `infer_s` differences must not be interpreted as MSA compute differences.

---

## 4. Recommended Next Research Phase (Phase 3)

1. **Diagnose & Eliminate `fast_resdb2a3m` 3-Iter Export Bottleneck (`245.7 s` vs native `57.2 s`) + Isolate 12-Family Pre-Dedup Split-DB Gap**: Profile stage-by-stage I/O, sorting, and CIGAR projection in `fast_resdb2a3m` on `ultra_fast_3iter` (`80,149+` alignments), and isolate why `12/60` Retrieval-60 families differed pre-dedup between split-DB `gpuserver` and monolithic `targetDB_gpu`.
2. **DEV-Only Strategy Design Before Any New Blind Panel**: Compare `ultra_fast_3iter`, `ultra_fast_default`, and length-/depth-gated short-RNA escalation on DEV (never re-using Held-Out-33 for tuning), quantify inference jitter on repeated identical inputs, and validate any frozen next-gen policy on a newly isolated post-cutoff confirmation set.
