# Ultra-RNA-MSA

Unified high-performance RNA Multiple Sequence Alignment engine (`ultra-rmsa` Python orchestrator + AVX-512 C / CUDA kernels + length-guarded `Linclust-90` GPU database) replacing legacy Perl `rMSA.pl`.

## Headline Results

Evaluated on `1× NVIDIA H800 80GB` + `24-core AVX-512 CPU` across controlled DEV benchmarks (`500 MB` slice), full-scale **AF3 production databases (`28.92M` sequences / `27.31 GB`)**, and **zero-leakage post-2021 experimental RNA 3D folding (`Protenix-v2 464M`, cutoff `2021-09-30`)**:

| Track / Mode | Scope & Database | Speed | Accuracy / Equivalence | Artifact |
|---|---|---|---|---|
| **`ultra-rmsa --mode strict`** (`opt7`, Pure 24-core CPU) | Replaces `rMSA.pl` end-to-end (`500 MB` DEV 3 buckets) | **`7.71×`** vs A1 (`9,124.5 s → 1,183.4 s`; Perl `opt7` `1,181.0 s`) | **Strict 0-bit identical** `query.afa` SHA-256 across **all 3/3 buckets** (`r_le300_01`, `r_b301_450_01`, `r_gt450_01`), exact `query.dbn` & `contact.txt` parity, 11/11 hardened unit tests PASS | [`ultra_rmsa/`](ultra_rmsa/), [`reports/data/py_strict_3bucket_summary.json`](reports/data/py_strict_3bucket_summary.json) |
| **`ultra-rmsa --mode fast`** (`AF3_c90` Full-Scale GPU + `fast_resdb2a3m`) | Unified 90%-clustered full AF3 DB (`28.92M → 14.10M` reps, `18 GB`) + O(1) `binidx` C++17 exporter | **`2.97 s/q`** (`batch-15`: `44.49 s`) / **`4.63 s/q`** (`batch-6`: `27.76 s`) / **`6.69 s/q`** (`batch-3`: `20.06 s`); `fast_resdb2a3m` **`0.138 s`** (**`79×`** vs `result2msa` `10.89 s`, **`54×`** vs `convertalis` `7.45 s`) | **100% exact parity** on all `13,174/13,174` intervals vs `result2msa` and `13,165/13,165` full-IUPAC vs `convertalis`; `0/13,165` orientation errors; `K-1/K/K+1` saturation & exact ties verified; **#1 on dev Post-2021 `Protenix-v2`** (Top-1 TM **`0.6091`**, Best-5 TM **`0.6574`**) | [`rmsa-opt/fast_resdb2a3m/`](rmsa-opt/fast_resdb2a3m/), [`reports/data/p2_track1_h800_summary.json`](reports/data/p2_track1_h800_summary.json) |
| **Shadow `fp7 → 2Di` GPU Prefilter (`libmarv sm_90`)** | Exact Infernal 1.1.3 runtime `rbv/xBv/T` upper-envelope on H800 (`23 CMs × 4 modes` + 3-model `[358,504,1533]` adversarial + `256.6 Mb` RNAcentral) | **`6.4–99.2 ms`** per `256.6 Mb` scan (`250×–464×` vs 1-core CPU SSV); archived as verified zero-miss shadow (`0.975×–1.098×` replay vs unmodified 24-core `qcmsearch`) | **`FN = 0`** across `1.43M` 2Mb checks, `246` adversarial checks (`max_score=4,777 > 2048`, truncated-CM negative control `rc=1`, per-chunk `int8 == no-int8`), and `387,967` 256.6 Mb positives; **100% byte-identical vs unmodified native `qcmsearch`** | [`benchmarks/shadow_fp7/`](benchmarks/shadow_fp7/) |
| **Track C: `Infernal-GPU V4` (`cmcalibrate`)** | 4-mode GPU `cmcalibrate` (5-CM DEV panel, E2b `CMRenormalize` fix) | **`5.253×`** (`1,345.6 s → 256.2 s`) | `ECMLC` max `\|Δμ\| = 0.00155 bits`, `ECMGC = 0.00350 bits` | [`infernal-gpu-opt/`](infernal-gpu-opt/) |
| **Track I: `Infernal-GPU V4` (`cmsearch`)** | GPU `cmsearch` (`20 CM × 2 Mb` DEV panel) | **`3.525×`** (`585.9 s → 166.2 s`) | `19/20` CMs exact; `RF00028` (`LCAE01000016.1/1-627`) pinned open 7-nt `seq_to` boundary drift (`459 → 452`, `Δscore = -0.0054 bits`) | [`infernal-gpu-opt/`](infernal-gpu-opt/), [`reports/data/rf00028_v4_boundary_pin.json`](reports/data/rf00028_v4_boundary_pin.json) |

---

## Zero-Leakage Post-2021 Experimental RNA 3D Folding (`Protenix-v2`)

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

# 5. Run unit & E2 cache adversarial tests
python3 -m unittest discover -s tests -v
python3 rmsa-opt/tests/test_e2_cmcalib_cache.py
```

---

## Repository Structure

```text
Ultra-RNA-MSA/
├── README.md
├── pyproject.toml
├── ultra_rmsa/                                # Unified Python orchestrator (replaces rMSA.pl)
│   ├── cli.py                                 # `ultra-rmsa` CLI (run / build-db / ss / nf)
│   ├── config.py                              # Typed configs + binary auto-discovery
│   ├── strict_engine.py                       # 0-bit equivalent Python replacement of rMSA.pl opt7
│   ├── fast_engine.py                         # Linclust-90 + Riboseek GPU + optional cmalign/qcmsearch
│   ├── auto_engine.py                         # Adaptive fastNf router with automatic strict fallback
│   ├── db_builder.py                          # Length-guarded (<=10kb) Linclust-90 + GPU DB + SSI builder
│   ├── ss_prior.py                            # RNAfold MFE & RibonanzaNet2 SHAPE-guided folding
│   └── utils.py                               # FASTA/A3M/AFA utils, fastNf wrapper, StageTracer
├── tests/test_ultra_rmsa.py                   # Unit tests (15/15 PASS; strict/auto versioned/orientation/CIGAR/T-U Nf)
├── rmsa-opt/                                  # Track A C/C++ kernels, Infernal AVX-512 + E2, & fast_resdb2a3m O(1) exporter
├── infernal-gpu-opt/                          # Track C & I CUDA kernels + E2b CMRenormalize fix
├── benchmarks/
│   ├── p01/                                   # Deterministic runner, comparator, panel manifests
│   ├── patches/riboseek_b33c5c3_h800.patch    # 4 upstream bug fixes for Riboseek b33c5c3 on H800 sm_90
│   ├── shadow_fp7/                            # Zero-miss (FN=0) fp7->2Di libmarv H800 shadow prefilter + proof
│   └── nextgen/                               # Cluster90 hybrid, 2x2 b33c5c3 ablation & Protenix-v2 3D scripts
└── reports/
    ├── TECHNICAL_REPORT.md                    # Full consolidated technical report (ZH)
    ├── H800_Infernal_rMSA_5x_Plan.md          # Original optimization blueprint
    ├── TASK_LOG_dev_audit.md                  # Peer-reviewed engineering audit log (§1–§32)
    └── data/                                  # All verified raw JSON benchmark results & SHA-256 manifests
```
