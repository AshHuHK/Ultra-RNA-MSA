# Database B result tables · 2026-12-31

[English report](../../B_DATABASE_20261231.md) · [中文报告](../../B_DATABASE_20261231.zh-CN.md)

The tables support recalculation of the published summaries without disclosing sequences, accessions, raw alignments or validation queries. They contain observations from development experiments. No software defaults changed. Files use UTF-8, tab separators, fractions for rates, percentage points for `_pp` and seconds for timing. Blank cells mean unavailable or inapplicable.

| File | Unit of observation | Use |
|---|---|---|
| [snapshot.json](snapshot.json) | One snapshot | Cutoff in UTC, software identifiers, database sizes, initial run, identifier checks and reuse audits |
| [batches.tsv](batches.tsv) | One completed search batch | Parameters, primary export time, cohort summaries and exploratory screen |
| [development.tsv](development.tsv) | One batch and development family | Recalculate retrieval, depth, cumulative candidate counts and failure stages |
| [supplemented.tsv](supplemented.tsv) | One integrated trial and family | Additional records, projections, final recall and annotated precision after HMM verification |
| [paired_timing.tsv](paired_timing.tsv) | One control and trial | Whole-batch comparison in observed AB or BA order, with and without GPU service startup |
| [matched.tsv](matched.tsv) | One of five selected variants vs `D01_control` | Full rankings and equal-count comparisons |
| [matched_families.tsv](matched_families.tsv) | One variant and family | Per-query limits, paired recalls, labelled counts and differences |
| [historical.tsv](historical.tsv) | One cohort and method | Existing historical rMSA outputs and initial B outputs on 23 distinct queries |
| [short_probe.tsv](short_probe.tsv) | One database | Independent single-sequence nhmmer checks on the 15 short queries |

## Which times and scores belong together?

`batches.tsv` stops at primary export. For `J02_combined` and `J03_combined` the `before_supplement` rows describe only the rescoring stage through its first export. Use the `dev` rows of `paired_timing.tsv` and final values in `supplemented.tsv` for the full combined method. `trial_extra_s` measures the entire interval after primary export, including intermediate checks. In each panel compute the saving as `1 − mean(trial_s) / mean(control_s)`. A is the control, B the trial in the order column.

`a3m_equal` compares the integrated output with the supplemented pilot on `dev`. On `short` it compares reuse with the paired control. The initial 23-query batch has separate timing in the manifest. The single-batch ratio in the development table of `batches.tsv` divides the reference `D01_control` time by the individual primary export time. Use the paired measurements for a timing claim.

## Counting and ranking

- `dev` comprises 24 labelled families. `short` and `long` split the historical development queries at 105 nt. `decoy` uses the same 24 shuffled controls across configurations. `raw_nonempty` counts controls with any interval, before projection filtering.
- `raw` counts intervals. `hits` counts non-self, distinct query-column projections after ignoring lowercase insertions and dots, normalizing U/T and mapping nonstandard bases to N. Gaps remain. `cov80` counts projections covering ≥80% of the query. Nf includes the query. It sums inverse neighbourhood sizes over the distinct projections, then divides by the square root of query length. Equal gaps match. The implementation accepts at most `int((1.0 - 0.8) * length)` mismatches. `nf80` filters by coverage, `nf300` uses the first 300 distinct non-self rows plus the query.
- `exact_B` and `same_set_B` count queries with identical A3M files and identical projection sets, respectively, compared with initial B. `gain` and `lost` count projection-set differences. `exact_outputs` counts identical development A3Ms against `D01_control`. `improved` and `worsened` refer to per-family recall.
- Labelled retrieval counts unique parent keys for each query, retaining the best interval. The order is ascending E-value, descending bit score, then ascending key. `true_hits / positive_count` gives recall. `true_hits / (true_hits + other_annotated)` gives annotated precision. Macro means weight evaluable families equally. `annotated_precision_n` counts evaluable families. `unknown_or_ambiguous` records occupy ranks. The suffix `300` limits each ranking independently. `known300` includes both same- and other-family records.
- `proposed_by_round_*` counts cumulative unique annotated positives seen through that round. `positive_count = true_hits + not_proposed + proposed_not_retained`. The ceiling equals one minus the fraction never proposed.
- In `matched_families.tsv`, `equal_limit` caps the smaller list at 300 and `full_equal_limit` takes the smaller list without a cap. `delta_pp` uses the capped comparison. `full_delta_pp` uses both original untruncated lists. `full_equal_baseline` and `full_equal_trial` use the uncapped matched limit. The `loo_min_pp` columns in `matched.tsv` give the smallest mean difference obtained by leaving out one family.
- The development screen resamples the 24 paired families 20,000 times using NumPy `default_rng(770)`. Each `lcb` is the fifth percentile of a paired mean difference against `D01_control`. Passing requires lower bounds ≥−0.01 for recall and annotated precision on full lists and the first 300, complete precision data and no drop in families with a true hit. The same development set was reused across trials. This exploratory criterion cannot establish independent non-inferiority.

## Main search settings

`k` maps to `--max-seqs`, `ev` to `-e` and `ep` to `--e-profile`. One retrieval round can examine both strands. A candidate budget per pass does not cap the total number of exported intervals.

| Mode | Change relative to the base arguments |
|---|---|
| `base` | Standard Direct, with the listed rounds and thresholds |
| `profile_cache` | Reuse unfiltered candidate lists in round three when the strand inputs and settings match |
| `revisit` | Rescore the union of candidates from two scans with an updated profile |
| `global_weight` | `--wg 1` |
| `soft_bias` | `--comp-bias-corr-scale 0.5` |
| `mask_profile` | `--mask-profile 1` |
| `diverse_profile` | `--max-seq-id 0.8` |
| `query_cov50`, `query_cov80` | `--cov-mode 2` with `-c 0.5` or `-c 0.8` |
