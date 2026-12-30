# Phase 4 (`§86–§97`) Zero-Leakage Evaluation, Custodian Firewall & Archived `W2` Reference

> **Production Default Notice**: Per unanimous double-`CONVERGED` final adjudication (`§96–§97`), **native `Direct 3-iter` remains the production default** in `ultra-rna-msa`. The `W2` algorithm (`w2_final_round_archived.py`) passed all speed gates (`exec89` batch, `exec91` L3, `exec93` unseen batch) and all 4 blind recall gates (`+3.383 pp`), but **did not pass** the pre-registered fixed-paired macro precision safety gate (`R25C LB95 = -3.552 pp < -1.00 pp`) or 3D folding superiority (`ΔTop-1 TM = +0.00159` on a 12-target exploratory pilot). It is preserved here strictly as a reproducible archived research candidate.

## Scripts

| File | Role |
|---|---|
| `devf_3d_eval_harness.py` | Zero-leakage custodian firewall (`validate_custodian_panel`), exact Clopper-Pearson 95% upper bound, 20,000-draw paired bootstrap, and balanced `DEV-F` variance decomposition (`v_r`, `v_s`, `v_g`, `primary_paired_sd`). Run `--selftest` offline. |
| `panel_checks.py` | Independent cross-verifier of custodian firewall (`groups`) and `DEV-F` variance decomposition (`pilot`). |
| `score_confirm_ret_blind.py` | Pre-frozen blind retrieval scorer for unseen Rfam confirmation panels (`confirm_ret`). Run `--selftest` offline. |
| `build_confirm_ret_panel.py` | Deterministic clan-disjoint, bidirectional/RC (`>=80%/80%`) sequence-screened unseen Rfam panel builder. |
| `build_devf_confirm3d_panel.py` & `finalize_panel_3d.py` | Post-cutoff RCSB RNA 3D discovery, Rfam/clan + sequence transitive closure, and joint firewall validator (`panel_checks.py` + `devf_3d_eval_harness.py`). |
| `prepare_panel_3d_refs.py` | Experimental mmCIF `C1'` coordinate & `obs_mask` extractor for frozen `bench_protenix_3d_msa.py`. |
| `w2_final_round_archived.py` | Archived frozen `§86/§89` `W2` final-round module (SHA-256 `3fed2cb8...`), kept for reproducibility only. |

## Offline Self-Tests

```bash
python3 benchmarks/phase4_beat_riboseek3/devf_3d_eval_harness.py --selftest
python3 benchmarks/phase4_beat_riboseek3/panel_checks.py
python3 benchmarks/phase4_beat_riboseek3/score_confirm_ret_blind.py --selftest
```
