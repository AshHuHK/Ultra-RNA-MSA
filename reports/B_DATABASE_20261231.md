# Database B benchmark · speed, retrieval and short-query coverage

[中文报告](B_DATABASE_20261231.zh-CN.md) · [Batch results](data/b_20261231/batches.tsv) · [Data guide](data/b_20261231/README.md)

Snapshot taken on 2026-12-31 00:59:25 UTC. The [run manifest](data/b_20261231/snapshot.json) covers **67 completed batches** including timing repeats, with 31 on labelled families, 18 on short queries, 3 on long queries and 15 on shuffled controls. The original 23-query comparison and 30 single-database diagnostics are separate.

**Keep three-round Direct as the default.** Two database scans followed by candidate rescoring and HMM verification saved **14.42%** of batch time in two paired tests. One family accounted for most of the measured recall gain. Separately, relaxing the search threshold raised full-list recall to **92.34%**. The advantage disappeared when each method returned the same number of records per query. The 24-family holdout remains unused. No structure predictions were evaluated.

## Measured trade-offs on 24 development families

| Search | Ready time (s) | Macro recall | Precision on annotated hits | Evidence |
|---|---:|---:|---:|---|
| Three scans, K = 5,000 | 220.03 | 90.18% | 98.93% | J01 and J04 mean |
| Two scans, rescore, verify and export | 188.29 | 91.11% | 99.29% | J02 and J03 mean, including supplementation |
| Three scans, K = 5,000, E = 0.1 | 222.68 | 92.17% | 98.69% | `A_dev_78feb6e8`, one batch |
| Three scans, K = 10,000, E = 0.1 | 228.17 | 92.34% | 98.68% | `A_dev_cf9b7841`, one batch |

The comparison uses a single B database and two H800 80 GB GPUs with 16 CPU threads. Ready time runs from query database creation through search, key remapping and file export with the GPU service ready. The combined runs include verification, supplemental A3M export and projection checks. Database construction and downstream label scoring are excluded.

### Where the speedup came from

The standard search runs a GPU prefilter over both strands in each of three rounds, then aligns candidates on CPU and restores parent coordinates. Rounds one and two update the profile. The combined variant skips the third full scan. It merges the first two candidate lists per strand by target chunk, keeping the latest entry, and runs round-three alignment under the updated profile. A separate HMM checks previously nominated records absent from the results.

The HMM uses the query and up to 63 distinct projections with E ≤ 10⁻⁵ and ≥80% query coverage. It considers parent sequences 0.8–2 times the query length. The search uses `nhmmer` with `-Z 216370.387408`, E ≤ 0.001 and ≥80% model coverage. These E-values have no independent calibration on the preselected pool. Added hits are aligned to the query-anchored model and exported with insertions preserved.

- The [two timing pairs](data/b_20261231/paired_timing.tsv) ran in opposite orders. Ready times were 218.84 → 188.71 s and 221.22 → 187.88 s. The ratio of means was 1.17×. Including service startup, means were 246.33 → 217.12 s, a saving of 11.86%. Two pairs give limited evidence on timing variability.
- In each repeat the HMM added 61 same-family, zero other-family and 69 unclassified parent records to the rescored output. These produced 62 additional distinct projections, all at ≥80% coverage. The final A3M files matched the supplemented pilot for 24/24 queries. This check measures repeatability of the combined method.
- Compared with three scans, [two families gained recall and three lost recall](data/b_20261231/supplemented.tsv). Nineteen tied. Family D011 supplied 58 of the 61 same-family additions. Excluding it changed the mean gain from +0.9315 to −0.0054 percentage points. Wider validation is needed.
- Simply stopping at two rounds (`D02_two`) took 151.99 s with 86.38% recall. One round (`D05_one`) took 74.13 s with 65.51% recall. Both are single runs.

## How many records were returned?

The [family-level results](data/b_20261231/development.tsv) use `D01_control` as the three-round reference. Among 6,395 annotated positives, that run recovered 5,865. Another 349 never reached the candidate list and 181 were nominated but omitted from the final output. With K = 10,000 and E = 0.1 those counts became 5,948, 313 and 134. Ten families improved, 14 tied and none declined. The full-list gain was +2.16 percentage points, or +1.25 points after removing the largest contributor. Annotated precision fell by 0.24 points.

| Per-query ranking rule | Slots per arm | Control | K = 5,000, E = 0.1 | K = 10,000, E = 0.1 |
|---|---:|---:|---:|---:|
| Use every returned parent record | Varies | 90.18% | 92.17% | 92.34% |
| Match available counts, cap at 300 | 4,712 | 55.14% | 55.14% | 55.13% |
| Match available counts, no cap | 17,376 | 90.18% | 90.18% | 90.10% |

The [matched comparisons](data/b_20261231/matched.tsv) truncate both rankings to the smaller available count for each query. Unclassified hits occupy slots. The usual independent top-300 cutoff allows one method to fill more slots when the other returns fewer than 300. That difference explains why the two analyses can disagree. At matched counts the extra full-list recall provides no evidence of improved ranking for these two settings.

The highest-recall run returned 17,717 query–parent pairs. Only 6,057 had a unique family label, including 5,948 same-family and 109 other-family pairs. The remaining 11,660 were unclassified. Precision was 98.20% pooled and 98.68% averaged across families. The same output contained 7,037 distinct non-self projections. Multiple parent records can produce the same projection.

One of 24 dinucleotide-preserving shuffled queries produced a low-coverage interval at K = 10,000 and E = 0.1. None did at K = 5,000 and E = 0.1. Repeated configurations use the same 24 controls, so these counts give limited evidence about background matches.

## What happened to the original 23 queries?

[Historical comparison](data/b_20261231/historical.tsv) uses existing `rMSA -fast=1` alignments for 23 distinct CASP17 development queries. Historical rMSA was never rerun. The different machines, databases and execution schedules preclude a controlled speed ratio. B completed in 369.06 s with the server ready or 396.38 s including startup.

| Metric | Archived rMSA | Three-round B |
|---|---:|---:|
| Queries with a distinct non-self projection | 21/23 | 10/23 |
| Short queries with a hit, ≤105 nt | 13/15 | 2/15 |
| Long queries with a hit, >105 nt | 8/8 | 8/8 |
| Queries with a ≥80% coverage hit | 20/23 | 8/23 |
| Total distinct non-self projections | 30,772 | 23,724 |
| Projections covering ≥80% of the query | 7,120 | 2,797 |
| Median Nf | 2.722 | 0.158 |

**Short queries remain the main failure case.** Of 334 distinct query–accession pairs from the 11 newly empty queries, 214 matched a B database header and five matched a candidate in any round. Identifier overlap alone cannot establish sequence or interval equivalence. Increasing K to 20,000 still left 13 short queries empty. [Separate single-query nhmmer diagnostics](data/b_20261231/short_probe.tsv) on Rfam and RNAcentral also found no interval at E ≤ 0.001 for those 13 queries.

On this short panel, reusing the prefilter result only when both strand inputs and search settings matched the previous round avoided 28 of 30 strand searches in round three. Mean ready time fell from 171.52 to 156.06 s (9.01%). In both timing pairs, all 15 A3Ms, hit tables, alignments and alignment indices matched their paired controls byte for byte. The low number of changing profiles limits extrapolation to other query mixes.

Across eight long queries, requiring 50% query coverage raised the count of ≥80%-coverage projections from 213 to 400 while retaining hits for all eight. The 80% filter raised the count to 525 but left two queries empty. Total row count alone obscures this trade-off.

## Scope and interpretation

- B combines 37,105,891 AF3 `nt_rna` representatives (2023-02-23, 90% identity and 80% coverage), 10,164,232 Rfam full FASTA records and 40,270,776 RNAcentral records. The total is **87,540,899 parents and 108,185,193,704 bases**. The complete NCBI nt collection is outside this benchmark. Exact local Rfam and RNAcentral release identifiers remain unverified.
- The inputs were combined without additional clustering. Non-overlapping 10,000 nt chunks preserve long records. [Riboseek b33c5c3](https://github.com/steineggerlab/riboseek/tree/b33c5c3c1b64d751c771c7f1cfd01fbc80e0b907) used `--strand 2`, `--gpu 1` and `--gpu-sw 0`. K is `--max-seqs` per prefilter pass. The search and profile E thresholds default to 0.001. The relaxed runs in the first table keep the profile threshold fixed. The [v3 exporter](../rmsa-opt/fast_resdb2a3m/fast_resdb2a3m.cpp) writes the restored original sequence keys.
- The labelled panel has one Rfam seed query per family, with eight miRNA, eight C/D snoRNA and eight H/ACA snoRNA families. The split separates families and known clans and excludes shared forward or reverse-complement 24-mers across the panels and prior CASP queries. More remote homology or near duplicates may remain.
- Label assessment uses single-family RNAcentral annotations after search. Exact query copies and reverse complements in selected families are excluded from scoring. Macro recall averages each family's fraction of recovered annotated positives. Annotated precision averages same-family divided by all uniquely annotated hits for each evaluable family. Unclassified records remain unresolved. Depth, labelled agreement and downstream structural quality are separate outcomes.

The next decision is whether a candidate can maintain recall at equal per-query output counts and retain short-query coverage. That decision needs independent data and further paired timings before a default change.
