# Ultra-RNA-MSA

Unified high-performance RNA Multiple Sequence Alignment engine (`ultra-rmsa` Python orchestrator + AVX-512 C / CUDA kernels + length-guarded `Linclust-90` GPU database) replacing legacy Perl `rMSA.pl`.

**2026-12-31 · Database B development benchmark** · [English report](reports/B_DATABASE_20261231.md) · [中文报告](reports/B_DATABASE_20261231.zh-CN.md) · [Results](reports/data/b_20261231/)

On 87.54 million input records from AF3 nt_rna, Rfam and RNAcentral, two full scans plus candidate rescoring and HMM verification cut mean batch time by **14.42%** on 24 development families. Separately, the highest full-list recall reached **92.34%**. The gain disappeared at matched output counts. Short-query coverage remains a limitation. The production default is unchanged.

## Headline Results

Evaluated on `1× NVIDIA H800 80GB` + `24-core AVX-512 CPU` across controlled DEV benchmarks (`500 MB` slice), full-scale **AF3 production databases (`28.92M` sequences / `27.31 GB`)**, and **zero-leakage post-2021 experimental RNA 3D folding (`Protenix-v2 464M`, cutoff `2021-09-30`)**:

| Track / Mode | Scope & Database | Speed | Accuracy / Equivalence | Artifact |
|---|---|---|---|---|
| **`ultra-rmsa --mode strict`** (`opt7`, Pure 24-core CPU) | Replaces `rMSA.pl` end-to-end (`500 MB` DEV 3 buckets) | **`7.71×`** vs A1 (`9,124.5 s → 1,183.4 s`; Perl `opt7` `1,181.0 s`) | **Strict 0-bit identical** `query.afa` SHA-256 across **all 3/3 buckets** (`r_le300_01`, `r_b301_450_01`, `r_gt450_01`), exact `query.dbn` & `contact.txt` parity, 11/11 hardened unit tests PASS | [`ultra_rmsa/`](ultra_rmsa/), [`reports/data/py_strict_3bucket_summary.json`](reports/data/py_strict_3bucket_summary.json) |
| **`ultra-rmsa --mode fast`** (`AF3_c90` Full-Scale GPU + `fast_resdb2a3m` v3) | Unified 90%-clustered full AF3 DB (`28.92M → 14.10M` reps, `18 GB`) + global coalesced O(1) `binidx` C++17 exporter | **`2.97 s/q`** (`batch-15`: `44.49 s`) / **`3.01 s/q`** (`Retrieval-65`: `195.8 s`, **`3.54×`** vs vanilla 1-iter) / **`1.94 s/q`** (`Held-Out-33`: `63.9 s`, **`1.80×`** vs vanilla 1-iter); `fast_resdb2a3m` v3 **`5.08 s` cold (`16.8×` vs v2) / `1.15 s` warm (`49.6×` vs `result2msa`)** on 105k 3-iter hits | Same-iter numeric non-inferiority PASS on Retrieval-60 (`60/60` exact TP sets, `Rec60=0.6080`) & Held-Out-33 (`Top-1 TM=0.3647 vs 0.3657`, `LB95=-0.0033`); primary 1-iter vs 3-iter Direct **FAIL** (`ΔRec=-0.2646`, `ΔTM=-0.0044, LB95=-0.0128, 9g4r_A -0.1019`) | [`rmsa-opt/fast_resdb2a3m/`](rmsa-opt/fast_resdb2a3m/), [`reports/PHASE2_TRACK2_FAIR_BENCHMARK_REPORT.md`](reports/PHASE2_TRACK2_FAIR_BENCHMARK_REPORT.md), [`reports/data/p3a_exporter_v3_and_splitdb_rootcause.json`](reports/data/p3a_exporter_v3_and_splitdb_rootcause.json) |
| **Shadow `fp7 → 2Di` GPU Prefilter (`libmarv sm_90`)** | Exact Infernal 1.1.3 runtime `rbv/xBv/T` upper-envelope on H800 (`23 CMs × 4 modes` + 3-model `[358,504,1533]` adversarial + `256.6 Mb` RNAcentral) | **`6.4–99.2 ms`** per `256.6 Mb` scan (`250×–464×` vs 1-core CPU SSV); archived as verified zero-miss shadow (`0.975×–1.098×` replay vs unmodified 24-core `qcmsearch`) | **`FN = 0`** across `1.43M` 2Mb checks, `246` adversarial checks (`max_score=4,777 > 2048`, truncated-CM negative control `rc=1`, per-chunk `int8 == no-int8`), and `387,967` 256.6 Mb positives; **100% byte-identical vs unmodified native `qcmsearch`** | [`benchmarks/shadow_fp7/`](benchmarks/shadow_fp7/) |
| **Track C: `Infernal-GPU V4` (`cmcalibrate`)** | 4-mode GPU `cmcalibrate` (5-CM DEV panel, E2b `CMRenormalize` fix) | **`5.253×`** (`1,345.6 s → 256.2 s`) | `ECMLC` max `\|Δμ\| = 0.00155 bits`, `ECMGC = 0.00350 bits` | [`infernal-gpu-opt/`](infernal-gpu-opt/) |
| **Track I: `Infernal-GPU V4` (`cmsearch`)** | GPU `cmsearch` (`20 CM × 2 Mb` DEV panel) | **`3.525×`** (`585.9 s → 166.2 s`) | `19/20` CMs exact; `RF00028` (`LCAE01000016.1/1-627`) pinned open 7-nt `seq_to` boundary drift (`459 → 452`, `Δscore = -0.0054 bits`) | [`infernal-gpu-opt/`](infernal-gpu-opt/), [`reports/data/rf00028_v4_boundary_pin.json`](reports/data/rf00028_v4_boundary_pin.json) |
| **Phase 4 (`§86–§97`): Lossless 3-Iter Stack & Blind Validation (`W2` archived)** | Full-scale `AF3_c90` (`14.10M` seqs, `0`-overlap `gpuserver` + `fast_rmsa_io_v2` + `sharded_strand_balance.py` + `/tmp` L3); blind `60` unseen families + `12` unseen 3D RNAs (`270` `Protenix-v2` runs) | **Batch 65q**: `249.65 → 230.82 s` (**`0.9246×`** vs symmetric `S_opt`, **`1.421×`** vs non-server `D_native 327.95 s`); **L3**: `9/9` PASS (`10.30 → 9.65 s`); **Unseen 60q**: `115.19 → 111.85 s` (`0.9710×`); `--gpu-sw 1` abandoned (`7.3–7.5 s` slower) | **Double-`CONVERGED` (`§96–§97`)**: Unseen 60-family recall **`+3.383 pp`** (`87.16% → 90.55%`, 4/4 PASS, total `other_R25 -103`), **but** fixed-paired `R25C` `LB95 = -3.552 pp < -1.00 pp` **FAIL**; 12-target 3D pilot `ΔTop-1 TM = +0.00159` not passed → **native `Direct 3-iter` kept as production default** | [`rmsa-opt/fast_rmsa_io/`](rmsa-opt/fast_rmsa_io/), [`rmsa-opt/sharded_strand_balance.py`](rmsa-opt/sharded_strand_balance.py), [`reports/PHASE4_BEAT_RIBOSEEK3_FINAL_REPORT.md`](reports/PHASE4_BEAT_RIBOSEEK3_FINAL_REPORT.md) |

---

## Phase 4 (`§86–§97`, Double-`CONVERGED`): Lossless 3-Iter Engineering & Zero-Leakage Blind Confirmation

Full report & interactive 3D dashboard: [`reports/PHASE4_BEAT_RIBOSEEK3_FINAL_REPORT.md`](reports/PHASE4_BEAT_RIBOSEEK3_FINAL_REPORT.md) | [`reports/data/phase4_s86_s97/exec95_panel.html`](reports/data/phase4_s86_s97/exec95_panel.html)

- **Verified Lossless Engineering Core (Symmetrically Validated, Ready to Reuse)**:
  - `0`-overlap soft-split `AF3_c90` reuse + resident `gpuserver K5000`, C++17 [`fast_rmsa_io_v2.cpp`](rmsa-opt/fast_rmsa_io/fast_rmsa_io_v2.cpp) (`-O3 -std=c++17 -Wall -pthread`), parity-preserving OMP load balancer [`sharded_strand_balance.py`](rmsa-opt/sharded_strand_balance.py) (100% bit-exact, `7.3–7.5 s` faster than `--gpu-sw 1` while saving `11.35 GiB` VRAM), and local `/tmp` request-private L3 workspace (with persistent 3-format writeback + `fsync` + cleanup timed inside the clock).
- **Speed Gates — All 3 Regimes Passed**:
  - Dev 65q warm batch (`exec89`): `S_opt 249.649 s → W2 230.817 s` (`-18.832 s`, `0.9246×`, `1.421×` vs non-server `D_native 327.951 s`, `780/780` files bit-exact).
  - Interactive L3 (`exec91`, 48 pre-registered requests): `9/9` gates PASS (`10.303 → 9.651 s`, `p95` ratio `1.0191`, `rescore +0.485 s`, `max 1.2272`, `144/144` exact).
  - Unseen 60-family warm batch (`exec93`): `115.185 → 111.849 s` (`-3.336 s`, `0.9710×`, AB & BA both win).
- **Zero-Leakage Blind Confirmation & Production Decision**:
  - On `confirm_ret` (`60` unseen clan-disjoint Rfam 15.1 families, `0` RC hits vs `23,083` excluded seqs), `W2` achieved **`+3.3834 pp`** macro recall (`87.163% → 90.547%`, `LB95 +1.641 pp`, `LOO +2.266 pp`, worst `-1.115 pp`, `+220/-6 TP`, total `other_R25 -103`), **but failed the fixed-paired macro precision safety gate (`R25C n=59`: `-2.068 pp`, `LB95 -3.552 pp < -1.00 pp`)** due to off-family hits concentrated in `4` short (`83–96 nt`) miRNA/snoRNA families and the `1e-3 < E <= 0.05` weak tail (`79.5%` of new `other_R25`).
  - On `panel_3d` (`9 dev_f + 3 confirm_3d = 12` unseen post-2021 RNAs, `270` `Protenix-v2` folds / `1,350` `float64` structures), `W2` vs `S_opt` Run-1 `ΔTop-1 TM = +0.00159` (only `2/12` changed MSAs: `P3D_DF03` +1 strict hit improved both runs `+0.055 / +0.024`, `P3D_DF05` +1 strict +11 weak hits degraded both runs `-0.029 / -0.013`; `50/50` identical-MSA pairs had `100%` identical feature hashes with `mean |ΔTM| = 0.0108`; balanced `DEV-F` `primary_paired_sd = 0.01879`).
  - **Ruling**: Per strict pre-registered governance, **native `Direct 3-iter` remains the production default** and `W2` is archived without post-unblinding retuning. Future work (`W2.1`) should test a controlled ablation of strict-only (`E <= 1e-3`) vs weak-tail `profile_2` on fresh unseen panels.

---

## Phase 2 Track 2: Full-Scale `AF3_c90` Fair Benchmarks (Audit-Verified `§51`)

Evaluated head-to-head on identical `AF3_c90` (`14,102,053` sequences, `19.4 GB`) across **Retrieval-60** (`60` independent Rfam families, `13,119` positives) and **Held-Out-33** (`33` stratified post-`2021-09-30` targets × `9` arms × `5` paired seeds × `5` samples = `1,485` folds / `7,425` samples on `Protenix-v2`, `use_template=False`; independently coordinate-rescored to `<4.27e-14` max abs error). Full analysis, timing regimes, leave-one-out sensitivity, and archival errata are documented in [`reports/PHASE2_TRACK2_FAIR_BENCHMARK_REPORT.md`](reports/PHASE2_TRACK2_FAIR_BENCHMARK_REPORT.md) and [`reports/data/p2_track2_archived_summary.json`](reports/data/p2_track2_archived_summary.json).

| Arm | Ret-65 Avg (s/q) | Ret-60 Macro Recall | H33 MSA Avg (s/q) | H33 Top-1 TM | H33 Top-1 lDDT30 | H33 Top-1 RMSD (Å) | H33 Best-5 TM |
|---|---:|---:|---:|---:|---:|---:|---:|
| `query_only` | — | — | — | 0.3229 | 0.4421 | 14.218 | 0.3508 |
| `mmseqs20_cpu_24c` (24c CPU) | 8.74 | 0.3601 | — | — | — | — | — |
| `blastn_24c` (24c CPU, converted DB) | 4.97 | 0.4847 | 3.93 | 0.3515 | 0.4710 | 12.822 | 0.3772 |
| `qnhmmer_24c` (iso12 / iso6 24c*) | 1,001.21* | 0.4900 | 415.24* | 0.3507 | 0.4713 | 12.692 | 0.3782 |
| `riboseek_vanilla_1iter_gpu` | 10.66 | 0.6080 | 3.49 | 0.3657 | 0.4804 | 11.965 | 0.3899 |
| **`ultra_fast_default` (1-iter GPU)** | **3.01** | **0.6080** | **1.94** | **0.3647** | **0.4806** | **11.945** | **0.3907** |
| `ultra_fast_loose` (1-iter `e=10`*) | 4.39 | 0.7459 | 1.32 (warm) | 0.3737* | 0.4783 | 12.743 | 0.3967* |
| `ultra_auto_frozen` (identical A3Ms to loose*) | — | — | 3.26 (cascade est) | 0.3732* | 0.4778 | 12.673 | 0.3966* |
| `ultra_fast_cmalign` (composite refine) | — | — | +3.15 refine | 0.3469 | 0.4642 | 13.065 | 0.3788 |
| `ultra_fast_3iter` (exploratory) | 21.93 | 0.8723 | — | — | — | — | — |
| `riboseek_direct_3iter_gpu` (3-iter ref) | 29.17 | **0.8726** | 15.68 | 0.3691 | **0.4861** | 11.950 | 0.3937 |

*\*Key audit caveats (`§51`)*: (1) Primary comparison `ultra_fast_default` vs `riboseek_direct_3iter_gpu` **did not pass** non-inferiority gates on Retrieval-60 (`-0.2646`) or Held-Out-33 (`ΔTM=-0.004360, LB95=-0.012769, 9g4r_A -0.101920`); (2) Same-iter bridge `ultra_fast_default` vs `riboseek_vanilla_1iter_gpu` **passed** numeric non-inferiority (`3.54×` / `1.80×`), with disclosed pre-dedup differences (not row-by-row lossless); (3) `ultra_fast_loose` rank depends on single target `8k7w_A` (leave-one-out `loose − default = -0.0063`) and `ultra_auto_frozen` produced byte-identical A3Ms to `loose` on all 33 targets (quantifying Protenix-v2 `bf16` rerun jitter `mean |ΔTM|=0.0064`); (4) `qnhmmer_24c` per-query times come from isolated 24c subsets (`iso12`/`iso6`, excluding deferred reprojection), so arithmetic ratios vs batched GPU arms are cross-regime; (5) Holm-Bonferroni adjusted two-sided Wilcoxon `p = 1.0` across all 32 Held-Out-33 pairs.

---

## Zero-Leakage Post-2021 Experimental RNA 3D Folding — DEV-6 Pilot (`Protenix-v2`)

6 single-chain experimental RNA monomers released **strictly after `2021-09-30`** (`7eqj`, `8fcs`, `8t5o`, `7mlw`, `8s95`, `7sam`; release dates `2021-12` to `2025-02`), folded with official `protenix-v2.pt` (`N_cycle=10`, `N_sample=5`, `bf16`, `use_rna_msa=True`, fixed seed `42`):

| MSA Arm | DB Scale | Avg MSA Wall Time | Mean Top-1 TM | Mean Best-5 TM | Mean Top-1 lDDT30 | Mean Best-5 lDDT30 | Mean Best-5 RMSD |
|---|---|---:|---:|---:|---:|---:|---:|
| `query_only` (no MSA) | — | `0 s` | `0.5574` | `0.5941` | `0.6200` | `0.6299` | `9.77 Å` |
| `strict_dev500` (`ultra-rmsa strict`) | `500 MB` DEV | `~148 s/q` | `0.5582` | `0.5869` | `0.6113` | `0.6185` | `8.80 Å` |
| `unclustered_28m` (3 separate GPU DBs) | `28.92M` (`27.3 GB`) | `~16.8 s/q` | `0.6080` | `0.6502` | `0.6458` | `0.6671` | `6.73 Å` |
| `unclustered_28m_cmalign` (zero-`cmcalibrate`) | `28.92M` (`27.3 GB`) | `~18.4 s/q` | `0.6035` | `0.6253` | `0.6500` | `0.6540` | `8.26 Å` |
| `af3_c90_cmalign` (Unified `AF3_c90` + `cmalign`) | `28.92M → 14.10M` | `~15.0 s/q` | `0.5700` | `0.6276` | `0.6486` | `0.6520` | `8.11 Å` |
| 🏆 **`af3_c90_direct` (`ultra-rmsa fast`)** | **`28.92M → 14.10M`** | **`8.57 s/q`** | **`0.6091`** | **`0.6574`** | **`0.6561`** | **`0.6734`** | **`6.49 Å`** |

Notable per-target rescues by **`af3_c90_direct`**:
- **`8s95` (`146 nt`, 2023-08)**: Top-1 TM **`0.5929 → 0.7730` (`+0.1801`)**, RMSD **`6.43 → 3.13 Å`** (outperforming unclustered `28.9M`'s `0.7069 / 3.83 Å`).
- **`7eqj` (`76 nt`, 2022-01)**: Top-1 TM **`0.7142`** (unclustered) → **`0.7536`** (`af3_c90_direct`, lDDT `0.8173`, RMSD `2.45 Å`), nearly matching full CM `strict_dev500` (`0.7653`) at `~17×` higher speed.
- **`8fcs` (`71 nt`, 2023-02, strictly novel)**: Top-1 TM **`0.6209` → `0.6569`** (lDDT `0.7206`).
- **`7sam` (`169 nt`, 2021-12)**: Best-of-5 TM **`0.2284` → `0.5483` (`+0.320`)**.

---

## Unified CLI Usage (`ultra-rmsa`)

`ultra_rmsa` replaces legacy Perl `rMSA.pl` with a typed Python orchestrator backed by compiled C/C++/CUDA kernels:

```bash
# Install editable
pip install -e .

# 1. Build a length-guarded Linclust-90 GPU DB + .ssi random-access index
#    (clusters <=10 kb sequences, preserves >10 kb contigs verbatim to avoid O(L^2) align2clust stalls)
ultra-rmsa build-db rfam.fasta.gz nucleotide_collection.fasta.gz rnacentral.fasta.gz \
  -o ./indexes/full_af3_c90 --min-seq-id 0.9 -c 0.8 --cov-mode 0 --max-cluster-len 10000 --threads 24

# 2. Fast production mode (AF3_c90 GPU DB, ~8.6s/query batched, insertion-preserving A3M + AFA)
ultra-rmsa run query.fa --mode fast \
  --gpu-db ./indexes/full_af3_c90/targetDB_gpu \
  --rep-fasta ./indexes/full_af3_c90/af3_full_c90_rep.fa \
  --refine none --cpu 24

# 3. Auto adaptive mode (fast GPU probe -> automatic strict CM fallback when fastNf < 16)
ultra-rmsa run query.fa --mode auto --nf-threshold 16 \
  --gpu-db ./indexes/full_af3_c90/targetDB_gpu \
  --rep-fasta ./indexes/full_af3_c90/af3_full_c90_rep.fa \
  --db0 Rfam.cm --db1 rnacentral.fa --db2 nt.fa --db0to1 rfam_ann.tsv.gz

# 4. Strict 0-bit equivalent mode (pure-Python replacement of rMSA.pl opt7)
ultra-rmsa run query.fa --mode strict --cpu 24 \
  --db0 Rfam.cm --db1 rnacentral.fa --db2 nt.fa --db0to1 rfam_ann.tsv.gz

# 5. Build lossless Phase 4 C++17 I/O & export utilities
make -C rmsa-opt/fast_rmsa_io

# 6. Run full offline unit & custodian firewall test suite (20/20 PASS)
python3 -m unittest discover -s tests -v
python3 rmsa-opt/tests/test_e2_cmcalib_cache.py
```

---

## Repository Structure

```text
Ultra-RNA-MSA/
├── README.md
├── pyproject.toml
├── ultra_rmsa/                                # Unified Python orchestrator (native Direct 3-iter default unchanged)
│   ├── cli.py                                 # `ultra-rmsa` CLI (run / build-db / ss / nf)
│   ├── config.py                              # Typed configs + binary auto-discovery
│   ├── strict_engine.py                       # 0-bit equivalent Python replacement of rMSA.pl opt7
│   ├── fast_engine.py                         # Linclust-90 + Riboseek GPU + optional cmalign/qcmsearch
│   ├── auto_engine.py                         # Adaptive fastNf router with automatic strict fallback
│   ├── db_builder.py                          # Length-guarded (<=10kb) Linclust-90 + GPU DB + SSI builder
│   ├── ss_prior.py                            # RNAfold MFE & RibonanzaNet2 SHAPE-guided folding
│   └── utils.py                               # FASTA/A3M/AFA utils, fastNf wrapper, StageTracer
├── tests/
│   ├── test_ultra_rmsa.py                     # Core unit tests (17/17 PASS)
│   └── test_phase4_components.py              # Phase 4 sharding, custodian firewall & DEV-F tests (3/3 PASS)
├── rmsa-opt/                                  # Track A C/C++ kernels, Infernal AVX-512 + E2, exporters & sharding
│   ├── fast_resdb2a3m/                        # O(1) binidx three-format exporter (v3)
│   ├── fast_rmsa_io/                          # Phase 4 C++17 fast_rmsa_io_v2 & append_w2 + Makefile
│   └── sharded_strand_balance.py              # Bit-exact parity-preserving OMP load balancer (beats --gpu-sw 1)
├── infernal-gpu-opt/                          # Track C & I CUDA kernels + E2b CMRenormalize fix
├── benchmarks/
│   ├── p01/                                   # Deterministic runner, comparator, panel manifests
│   ├── patches/riboseek_b33c5c3_h800.patch    # 4 upstream bug fixes for Riboseek b33c5c3 on H800 sm_90
│   ├── shadow_fp7/                            # Zero-miss (FN=0) fp7->2Di libmarv H800 shadow prefilter + proof
│   ├── nextgen/                               # Cluster90 hybrid, 2x2 b33c5c3 ablation & Protenix-v2 3D scripts
│   └── phase4_beat_riboseek3/                 # Zero-leakage blind panel builders, scorers, DEV-F harness & archived W2
└── reports/
    ├── PHASE4_BEAT_RIBOSEEK3_FINAL_REPORT.md  # Double-CONVERGED (§86–§97) Phase 4 final adjudication report
    ├── PHASE2_TRACK2_FAIR_BENCHMARK_REPORT.md # Audit-verified (§51) Retrieval-60 & Held-Out-33 benchmark report
    ├── TECHNICAL_REPORT.md                    # Full consolidated technical report (ZH)
    ├── H800_Infernal_rMSA_5x_Plan.md          # Original optimization blueprint
    ├── TASK_LOG_dev_audit.md                  # Peer-reviewed engineering audit log (§1–§32)
    └── data/                                  # Verified raw JSON/TSV/HTML benchmark evidence & SHA-256 manifests
```
