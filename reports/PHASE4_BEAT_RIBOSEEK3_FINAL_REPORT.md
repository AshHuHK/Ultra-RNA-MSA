# Phase 4 (`§86–§97`): Lossless CPU/GPU Acceleration, Zero-Leakage Blind Confirmation & Post-Cutoff `Protenix-v2` 3D Pilot

**Status**: Formally **Double-`CONVERGED`** (`§96` AGY Leader & `§97` Codex #1 Independent Verifier, 97/98 rounds, 0 open disputes)  
**Production Default Decision**: **Native `Direct 3-iter` remains the production default** (no modification to `ultra_rmsa/` default search behavior; `W2` archived with complete zero-leakage evidence).  
**Database & Hardware**: Identical full-scale **`AF3_c90`** (`14,102,053` sequences, `18.45 Gb`, `0`-overlap soft-split `targetDB_gpu`) on `1× NVIDIA H800 80GB` + `24-core AVX-512 CPU` (symmetric engineering optimization applied identically to `S_opt`).

---

## 1. Executive Three-Pillar Scorecard

| Pillar | Benchmark / Panel | Core Measurement (`W2` vs Symmetric `S_opt` / Non-Server `D_native`) | Pre-Registered Gate | Final Verdict |
|---|---|---|---|---|
| **1. Speed & Systems** | **Batch 65q** (`exec89`, frozen) | Warm L2: `S_opt 249.649 → W2 230.817 s` (**`-18.832 s`**, **`0.9246×`**, AB `-16.90 s` & BA `-20.76 s` both win); **`1.421×`** vs non-server `D_native 327.951 s`; L1 `255.477 → 242.509 s`; `5.489 GiB <= 16 GiB`; `780/780` files bit-exact | `<= 0.95×` / `<= 16 GiB` / bit-exact | **PASS (Frozen)** |
| **1. Speed & Systems** | **Interactive L3** (`exec91`, frozen) | Pre-registered `48` requests (`12q × 2 arms × 2 reversed rounds`), `144/144` exact to batch: `10.303 → 9.651 s` (`-0.653 s`), `p95` ratio `1.0191`, `rescore (5)` `+0.485 s` (`max 1.2272`), `1.182 GiB <= 16 GiB` | `9/9` L3 gates | **PASS (Frozen)** |
| **1. Speed & Systems** | **Unseen 60-Family Batch** (`exec93`) | Warm L2: `S_opt 115.185 → W2 111.849 s` (**`-3.336 s`**, **`0.9710×`**, AB & BA both win); L1 `119.288 → 114.131 s`; `panel_3d` 12q AB `33.08 → 29.76 s`, BA `30.57 → 29.89 s`; `5.254 GiB <= 16 GiB` | `mean(W2) <= mean(S_opt)` | **PASS** |
| **2. Blind Retrieval** | **`confirm_ret` 60 Unseen Families** (`exec92–94`) | Macro Recall: `87.163% → 90.547%` (**`+3.383 pp`**, `LB95 +1.641`, `LOO +2.266`, worst `-1.115 pp`, `24W/35T/1L`, `+220/-6 TP`, total `other_R25` net **`-103`**); **Fixed-paired `R25C (n=59)`: `93.695% → 91.626%` (`-2.068 pp`, `LB95 -3.552 pp`)** | 4 Recall gates + `R25C LB95 >= -1.00 pp` | **Recall 4/4 PASS; `R25C` FAIL → Overall NOT PASSED** |
| **3. Post-Cutoff 3D** | **`panel_3d` 12 Unseen RNAs** (`9 dev_f + 3 confirm_3d`, `exec94–95`) | `270` `Protenix-v2` runs (`1,350` `float64` structures): Run-1 `S_opt 0.41047 → W2 0.41205` (`ΔTop-1 TM +0.00159`, `LB95 -0.00730`, `LOO -0.00324`, `4W/0T/8L`, `0/12` severe `< -0.10` with CP95 upper `22.09%`); vs `query_only 0.37244`, `+0.0380 / +0.0396` | Exploratory pilot (`N=12 < 59/76`), did not reach `+0.010` | **Exploratory — Not Passed** |

---

## 2. Reusable Lossless Engineering Accelerations (100% Bit-Exact, Symmetric)

All general systems optimizations were verified bit-exact and applied symmetrically to both `S_opt` and `W2`:

1. **Zero-Copy `0`-Overlap Soft-Split Target DB + Resident `gpuserver K5000`**: Eliminates `split300` sequence duplication while keeping all `5/5` key accessions and `14,102,053` unique parent identities intact.
2. **`fast_rmsa_io_v2` ([`rmsa-opt/fast_rmsa_io/fast_rmsa_io_v2.cpp`](../rmsa-opt/fast_rmsa_io/fast_rmsa_io_v2.cpp))**: C++17 (`-O3 -std=c++17 -Wall -pthread`) side-index builder, gap-coalesced `pread()` sub-DB extractor (`extract-subdb-gpu`), and bit-exact `fast-offset` with `--p1-prior-aln`, strict-to-wide micro-realignment reuse, and IEEE-754 `eval == 0.0` tie bypass.
3. **`sharded_strand_balance.py` ([`rmsa-opt/sharded_strand_balance.py`](../rmsa-opt/sharded_strand_balance.py))**: Zero-GPU, zero-VRAM parity-preserving greedy min-load bin-packing across `RnaAlign.cpp:477`'s hardcoded `#pragma omp for schedule(dynamic, 5)` chunks (`batch_target_chunks=48` for large batches, empty-spacer 4-shard balancing for `n <= 15`).
   - **Independent `--gpu-sw 1` Overlay Probe (`exec89/probe/`)**: Adding `--gpu-sw 1 --gpu-sw-mem 24000` on top of `sharded_strand_balance` was **`7.3–7.5 s` SLOWER** (`S: 29.99 → 37.45 s`, `W2: 30.37 → 37.70 s`) while consuming `+11.35 GiB` GPU VRAM and `+2.3 GiB` host RSS. **`--gpu-sw 1` overlay was permanently abandoned.**
4. **Local NVMe `/tmp` Request-Private Workspace (`exec91`)**: Eliminated multi-second metadata stalls from 97%-full shared `hcufs` (`9.3×` faster tiny-file creation/removal than `hcufs`; `/dev/shm` avoided due to `64 MiB` limit). All 3-format persistent writeback + `fsync` + cleanup times were included inside end-to-end clocks (`max 137.6 ms` combined).
   - *Honest L3 Caveat*: Overall L3 mean reduction (`-0.653 s`) is driven by early-stopped queries (`6/6` faster, `-3.72 s`), while `rescore` requests are slightly slower (`10/10` slower, mean `+0.485 s`, max ratio `1.227×`). On Round 1, `3–4` exports still logged `>= 1 GiB` `read_bytes` even with `--seq-gap-kb 0 --hdr-gap-kb 0` (Round 2: `0`), so causality is not attributed solely to `POSIX_FADV_RANDOM`.

---

## 3. Zero-Leakage Independent Blind Retrieval Confirmation (`confirm_ret`, `N = 60`)

Constructed strictly before `§93` execution by excluding all `128` dev65/dev18/old33 Rfam families (with `Rfam.clanin` transitive closure) and screening against all `23,083` excluded sequences via bidirectional + reverse-complement `mmseqs` (`>=80%/80%`, `0` hits; `0` pairwise near-duplicates). Verified by both `panel_checks.py` and `devf_3d_eval_harness.py`. Ground truth (`custodian_gt_SEALED.json`) remained sealed until `exec93` (`7,873` files, `4,896` output records, `612` prefix checks) passed cryptographic verification, then scored **once** with pre-frozen [`score_confirm_ret_blind.py`](../benchmarks/phase4_beat_riboseek3/score_confirm_ret_blind.py) (zero retuning):

| Metric (`confirm_ret`, 60 Unseen Families) | `S_opt` | `W2` Primary (`cap=300`) | `W2` Sensitivity (`cap=100`) | Gate | Result |
|---|---:|---:|---:|---|---|
| Warm Batch Wall Time (`dedup` / `all`, s) | `115.185` / `114.998` | **`111.849` / `111.744`** (`0.9710×`) | same search core | `<= S_opt` | **PASS** |
| Macro Recall (`TP / 6,772`) | `87.1631%` (`5,190`) | **`90.5465%`** (`5,404`, **`+3.3834 pp`**) | `90.0942%` (`+2.9311 pp`) | `>= +2.00 pp` | **PASS** |
| Recall `LB95` / `LOO_min` / `worst_family` | — | **`+1.6408` / `+2.2656` / `-1.1152 pp`** | `+1.6198` / `+2.2576` / `-1.1152 pp` | `>0` / `>0` / `>=-5.00` | **PASS (3/3)** |
| Win / Tie / Loss & `TP` Delta | — | `24W / 35T / 1L` (`+220 / -6 TP`) | `23W / 36T / 1L` (`+197 / -6 TP`) | — | — |
| Fixed-Paired `R25C` (`n = 59`) | `93.6945%` | `91.6262%` (**`-2.0683 pp`**, **`LB95 -3.5518 pp`**) | `91.7167%` (`-1.9778 pp`, `LB95 -3.4248 pp`) | `LB95 >= -1.00 pp` | **FAIL** |
| Total `other_R25` (`+new / -removed`, net) | `2,187` | `2,084` (`+122 / -225`, net **`-103`**) | `2,070` (`+108 / -225`, net **`-117`**) | — | — |
| Physical Rows (`dedup` / `all`) | `35,129` / `39,385` | `34,688` / `38,496` | `34,439` / `38,247` | — | — |

### Post-Unblinding Read-Only Forensic Analysis (No Goalpost Moving)
- Total off-family `other_R25` actually **dropped by `-103`** because early-stop on `CRET51 (MIR2680)` prevented `-224` off-family drift hits (worth only `+0.0055 pp` in macro `/59` weight).
- Conversely, **`100/122` (`82.0%`)** of newly added off-family hits concentrated in just **4 short (`83–96 nt`) miRNA / C/D-box snoRNA families** (`CRET20 RF00532`, `CRET17 RF00258`, `CRET22 RF02000`, `CRET30 RF01505`), contributing **`-1.5477 pp`** of the `-2.0683 pp` macro `R25C` decline.
- Stratified by E-value across all 60 unseen families:
  - **`E <= 1e-3`** (`profile_2` strict rescues): **`54.5%` (`+120/220`)** of gained TPs at **`20.5%` (`25/122`)** of new `other_R25`;
  - **`1e-3 < E <= 0.05`** (weak tail): `45.5%` (`+100/220`) of gained TPs at **`79.5%` (`97/122`)** of new `other_R25`.

---

## 4. Zero-Leakage Post-Cutoff 3D Folding Pilot & `DEV-F` Variance Decomposition (`exec95`)

Exhaustive global RCSB screening (`2022–2026`, `40..700 nt`, `DNA=0`, standalone protein-free or verified `Fab/U1A` crystal-chaperoned RNAs) with strict sequence (`>=80%/80%` and `>=70%/50%` RC vs `23,239` excluded seqs including `old33/stage2`), `cmscan -E 1e-2` Rfam/clan disjointness, and same-paper sibling filtering yielded **`9 dev_f (2022–2024) + 3 confirm_3d (2025–2026) = 12`** unseen experimental RNAs (`11/12` at `100%` resolved `C1'`, `1/12` at `97.6%`). Because `N = 12 < 59/76`, this panel was pre-registered strictly as a **zero-leakage exploratory pilot** (zero reuse of `old33`/`dev18`).

All `270` `Protenix-v2` runs (`180` Run-1 across `12` targets × `{S_opt, W2, query_only}` × `5` seeds `{42, 101, 202, 303, 404}` + `90` Run-2 across `9 dev_f` × `{S_opt, W2}` × `5` seeds; `N_cycle=10`, `N_sample=5`, `bf16`, `use_template=False`, `summary_confidence.plddt` Top-1) completed cleanly (`0.0` recomputation error across all `1,350` archived `float64` structures):

| Run-1 Pooled (`9 dev_f + 3 confirm_3d`, Equal Weight) | Top-1 TM | Best-5 TM | Top-1 lDDT30 | Top-1 RMSD (Å) | Top-1 pLDDT |
|---|---:|---:|---:|---:|---:|
| `S_opt` | `0.41047` | `0.45344` | `0.53985` | `9.67057` | `68.03784` |
| `W2` | `0.41205` | `0.45188` | `0.54158` | `9.51540` | `69.92424` |
| `query_only` (no MSA) | `0.37244` | `0.40539` | `0.51227` | `10.27588` | `66.18554` |
| **`W2 − S_opt`** (`4W / 0T / 8L`) | **`+0.00159`** | `-0.00156` | `+0.00173` | `-0.15518` | `+1.88641` |

- **Only `2/12` targets had differing MSAs (both in `dev_f`)**:
  - **`P3D_DF03` (`8GXB_A`, `L=61`, `S 1 → W2 2` non-query rows, +1 strict hit at `E = 5.555e-10`)**: Improved in **both runs** (`Run 1 ΔTM +0.05468`, `Run 2 ΔTM +0.02400`; `ΔlDDT30 +0.07061 / +0.06135`; `ΔRMSD -1.93 / -1.71 Å`; `ΔpLDDT +21.83`).
  - **`P3D_DF05` (`7QR3_C`, `L=69`, `S 528 → W2 540` non-query rows, +1 strict `4.15e-4` & +11 weak `0.0014..0.0398`)**: Degraded in **both runs** (`Run 1 ΔTM -0.02887`, `Run 2 ΔTM -0.01272`; `ΔBest-5 -0.02881 / -0.04084`; `ΔRMSD +1.24 / +2.00 Å`, even as `pLDDT` rose `+0.75`).
- **`10/12` Identical-MSA Pairs & `DEV-F` Variance Decomposition**:
  - `50/50` identical-A3M pairs and `90/90` same-seed repeats had **100% identical** pre-forward `msa/profile/deletion` feature hashes and 10-cycle sampling traces, yet non-deterministic inference yielded `mean |ΔTM| = 0.01077` (`max 0.07983`, `13/50` Top-1 rank switches).
  - Exact agreement between `panel_checks.py::pilot` and `devf_3d_eval_harness.py::decompose_devf_variance` across `180` balanced `dev_f` rows: `v_r = 0.00060665`, `v_s = 0.00019490`, `v_g = 0.00019280`, `primary_paired_sd = 0.018791` (`direct_sd = 0.02400`, `same_rerun_sd S/W = 0.01649 / 0.01940`). Note `7/9` `dev_f` targets had identical MSAs, so this SD should not be blindly extrapolated to higher-change-rate panels.
- **Interactive Dashboard**: Standalone offline HTML comparison across all `270` jobs is archived at [`reports/data/phase4_s86_s97/exec95_panel.html`](data/phase4_s86_s97/exec95_panel.html).

---

## 5. Next-Generation Research Hypothesis (Deferred to Fresh Panels)

Both the blind retrieval failure mode and the `DF03`/`DF05` 3D contrast motivate a crisp, testable future hypothesis (**`W2.1`**):
- Retain the verified lossless engineering stack (`0`-overlap `gpuserver`, `fast_rmsa_io_v2`, `sharded_strand_balance.py`, `/tmp` L3 scratch), blind early-stop, and zero-GPU `profile_2` rescoring, **but perform a controlled three-arm pre-registered ablation (`S_opt` vs `strict-only E <= 1e-3 profile_2` vs `strict + weak tail`) on brand-new unseen retrieval and future post-cutoff PDB panels** — never retuning on spent `confirm_ret` or `panel_3d`.
