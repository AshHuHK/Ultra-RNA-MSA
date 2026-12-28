#!/usr/bin/env python3
"""Verify on an IDENTICAL Riboseek resDB (full AF3_c90, 3 queries, -e 1e-3, --max-seqs 5000):
  1. Native Riboseek Direct (`result2msa --msa-format-mode 6` + `unpackdb`) vs
  2. Orientation-fixed long TSV (`convertalis ... qaln,taln`) projection
  3. Exact accounting of member overlap, orientation, insertions, per-query DNA vs legacy RNA fastNf,
     and stage wall times (`search`, `convert_short`, `result2msa+unpack`, `convert_long_qaln_taln`, `a3m_proj`).
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import time
from pathlib import Path

BASE = Path("/inspire/ssd/project/sais-lifescience/public/linzq_hzh/rmsa")
RIBO = BASE / "work_agy/riboseek_b33c5c3/build_h800/src/riboseek"
AF3_DIR = BASE / "indexes/full_af3_c90"
FASTNF = BASE / "work_agy/rmsa-opt/bin/fastNf"
OUT_DIR = BASE / "work_agy/exp_probes/s38_direct_vs_tsv"

import sys
sys.path.insert(0, str(BASE / "ultra-rna-msa"))
from ultra_rmsa.utils import a3m_to_afa_records, parse_fasta, revcomp_iupac, run_fast_nf_normalized, write_fasta


def run_cmd(cmd):
    t0 = time.perf_counter()
    p = subprocess.run([str(x) for x in cmd], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    return p.returncode, time.perf_counter() - t0, p.stdout


def main():
    if OUT_DIR.exists():
        shutil.rmtree(OUT_DIR)
    OUT_DIR.mkdir(parents=True)

    q3_fa = OUT_DIR / "q3.fa"
    q_seqs = {}
    with q3_fa.open("w") as fout:
        for b in ("r_le300_01", "r_b301_450_01", "r_gt450_01"):
            p = BASE / f"p01/panels/pilot_r_dev/queries/{b}.fa"
            seq = "".join(ln.strip() for ln in p.read_text().splitlines() if not ln.startswith(">"))
            q_seqs[b] = seq.upper().replace("U", "T")
            fout.write(f">{b}\n{q_seqs[b]}\n")

    q3_db = OUT_DIR / "q3_db"
    rc, dt_qdb, out = run_cmd([RIBO, "createdb", q3_fa, q3_db, "--dbtype", "2"])
    assert rc == 0, out[-500:]

    af3_raw = AF3_DIR / "targetDB"
    af3_split_gpu = AF3_DIR / "targetDB_split_gpu"
    res_db = OUT_DIR / "resDB"
    stmp = OUT_DIR / "tmp_search"

    # 1. Single shared search producing ONE identical resDB!
    rc, dt_search, out_s = run_cmd([
        RIBO, "search", q3_db, af3_raw, res_db, stmp,
        "--target-split-db", af3_split_gpu,
        "--gpu", "1", "--gpu-sw", "1",
        "--num-iterations", "1", "-e", "1e-3", "--max-seqs", "5000", "--threads", "24",
    ])
    assert rc == 0, out_s[-1000:]
    shutil.rmtree(stmp, ignore_errors=True)

    # 2a. Path A: Short-format convertalis (10 cols, NO qaln/taln)
    short_tsv = OUT_DIR / "hits_short10.tsv"
    rc, dt_conv_short, out_cs = run_cmd([
        RIBO, "convertalis", q3_db, af3_raw, res_db, short_tsv,
        "--format-output", "query,target,fident,alnlen,evalue,bits,qstart,qend,tstart,tend",
        "--threads", "24",
    ])
    assert rc == 0, out_cs[-500:]

    # 2b. Path B: Native Direct (result2msa --msa-format-mode 6 + unpackdb) on the SAME resDB!
    msa_db = OUT_DIR / "direct_msaDB"
    a3m_dir = OUT_DIR / "direct_a3m"
    a3m_dir.mkdir()
    rc, dt_r2m, out_r2m = run_cmd([
        RIBO, "result2msa", q3_db, af3_raw, res_db, msa_db,
        "--msa-format-mode", "6", "--threads", "24",
    ])
    assert rc == 0, out_r2m[-500:]
    rc, dt_unpack, out_up = run_cmd([
        RIBO, "unpackdb", msa_db, a3m_dir,
        "--unpack-suffix", ".a3m", "--unpack-name-mode", "1",
    ])
    assert rc == 0, out_up[-500:]

    # 2c. Path C: Long-format convertalis (12 cols WITH qaln,taln) on the SAME resDB!
    long_tsv = OUT_DIR / "hits_long12.tsv"
    rc, dt_conv_long, out_cl = run_cmd([
        RIBO, "convertalis", q3_db, af3_raw, res_db, long_tsv,
        "--format-output", "query,target,evalue,bits,fident,alnlen,qstart,qend,tstart,tend,qaln,taln",
        "--threads", "24",
    ])
    assert rc == 0, out_cl[-500:]

    # 3. Build orientation-fixed TSV A3M/AFA and compare 1-to-1 against Native Direct A3M/AFA!
    t_proj0 = time.perf_counter()
    by_q: dict[str, list[tuple]] = {k: [] for k in q_seqs}
    for ln in long_tsv.read_text().splitlines():
        c = ln.split("\t")
        if len(c) < 12:
            continue
        q = c[0]
        if q in by_q:
            by_q[q].append((
                float(c[2]), float(c[3]), float(c[4]), int(c[5]),
                c[1], int(c[6]), int(c[7]), int(c[8]), int(c[9]), c[10], c[11],
            ))

    per_query = {}
    for q, qseq_dna in q_seqs.items():
        qseq_rna = qseq_dna.replace("T", "U")
        L = len(qseq_dna)
        rows = sorted(by_q[q], key=lambda x: (x[0], -x[1], x[4], x[5], x[6], x[7], x[8]))

        # Fixed-orientation TSV projection (deduplicated per target)
        tsv_a3m_recs = [(q, qseq_rna)]
        tsv_targets = set()
        tsv_rev_targets = set()
        tsv_ins_total = 0
        for ev, bits, pid, alnlen, tgt, qs, qe, ts, te, qaln, taln in rows:
            if tgt in tsv_targets:
                continue
            tsv_targets.add(tgt)
            rel_rev = False
            if qs > qe:
                qaln = revcomp_iupac(qaln, rna=False)
                taln = revcomp_iupac(taln, rna=False)
                qs, qe = qe, qs
                ts, te = te, ts
                rel_rev = True
            elif ts > te:
                rel_rev = True
            if rel_rev:
                tsv_rev_targets.add(tgt)
            # Verify qaln matches query slice exactly!
            q_nogap = qaln.replace("-", "").upper().replace("U", "T")
            assert q_nogap == qseq_dna[qs - 1 : qe], f"Oriented qaln mismatch on {q} {tgt}!"
            buf = ["-"] * (qs - 1)
            qpos = qs - 1
            for qc, tc in zip(qaln, taln):
                if qc == "-":
                    if tc != "-":
                        buf.append(tc.lower().replace("t", "u"))
                        tsv_ins_total += 1
                else:
                    buf.append(tc.upper().replace("T", "U"))
                    qpos += 1
            if qpos < L:
                buf.extend(["-"] * (L - qpos))
            tsv_a3m_recs.append((tgt, "".join(buf)))

        tsv_a3m_p = OUT_DIR / f"{q}_tsv_fixed.a3m"
        tsv_afa_p = OUT_DIR / f"{q}_tsv_fixed.afa"
        write_fasta(tsv_a3m_p, tsv_a3m_recs)
        write_fasta(tsv_afa_p, a3m_to_afa_records(tsv_a3m_recs))
        tsv_nf_dna, tsv_nf_leg, _ = run_fast_nf_normalized(str(FASTNF), tsv_afa_p)

        # Find matching Native Direct A3M from unpackdb
        dir_recs = []
        for p in sorted(a3m_dir.glob("*.a3m")):
            recs = parse_fasta(p)
            if recs:
                s0 = "".join(ch for ch in recs[0][1] if not ch.islower()).replace("-", "").upper().replace("U", "T")
                if s0 == qseq_dna:
                    dir_recs = [(h, s.replace("T", "U").replace("t", "u")) for h, s in recs]
                    break
        assert dir_recs, f"Native Direct A3M not found for {q}"
        dir_a3m_p = OUT_DIR / f"{q}_direct.a3m"
        dir_afa_p = OUT_DIR / f"{q}_direct.afa"
        write_fasta(dir_a3m_p, dir_recs)
        write_fasta(dir_afa_p, a3m_to_afa_records(dir_recs))
        dir_nf_dna, dir_nf_leg, _ = run_fast_nf_normalized(str(FASTNF), dir_afa_p)

        dir_targets = [h.split()[0] for h, _ in dir_recs[1:]]
        dir_target_set = set(dir_targets)
        dir_ins_total = sum(sum(1 for ch in s if ch.islower()) for _, s in dir_recs[1:])

        # Check exact orientation & content overlap for shared targets
        tsv_by_t = {h: s for h, s in tsv_a3m_recs[1:]}
        dir_by_t = {}
        for h, s in dir_recs[1:]:
            t = h.split()[0]
            if t not in dir_by_t:
                dir_by_t[t] = s
        shared = tsv_targets & dir_target_set
        exact_a3m_matches = sum(1 for t in shared if tsv_by_t[t] == dir_by_t[t])
        shared_rev = tsv_rev_targets & dir_target_set
        exact_rev_matches = sum(1 for t in shared_rev if tsv_by_t[t] == dir_by_t[t])

        per_query[q] = {
            "total_tsv_rows": len(rows),
            "tsv_unique_targets": len(tsv_targets),
            "tsv_rev_targets": len(tsv_rev_targets),
            "tsv_a3m_rows": len(tsv_a3m_recs),
            "tsv_insertions_total": tsv_ins_total,
            "tsv_fastNf_dna": tsv_nf_dna,
            "tsv_fastNf_rna_legacy": tsv_nf_leg,
            "direct_a3m_rows": len(dir_recs),
            "direct_unique_targets": len(dir_target_set),
            "direct_insertions_total": dir_ins_total,
            "direct_fastNf_dna": dir_nf_dna,
            "direct_fastNf_rna_legacy": dir_nf_leg,
            "shared_targets": len(shared),
            "only_in_tsv_targets": len(tsv_targets - dir_target_set),
            "only_in_direct_targets": len(dir_target_set - tsv_targets),
            "shared_exact_a3m_match": exact_a3m_matches,
            "shared_rev_targets": len(shared_rev),
            "shared_rev_exact_a3m_match": exact_rev_matches,
        }
        print(
            f"  [{q}] tsv_uniq={len(tsv_targets)} (rev={len(tsv_rev_targets)}) direct_uniq={len(dir_target_set)} "
            f"shared={len(shared)} exact_a3m={exact_a3m_matches}/{len(shared)} (rev_exact={exact_rev_matches}/{len(shared_rev)}) "
            f"| Nf_dna: tsv={tsv_nf_dna:.4f} vs direct={dir_nf_dna:.4f}",
            flush=True,
        )
    dt_proj = time.perf_counter() - t_proj0

    # Clean bulky MMseqs DBs after audit
    for p in list(OUT_DIR.glob("resDB*")) + list(OUT_DIR.glob("direct_msaDB*")) + list(OUT_DIR.glob("q3_db*")):
        p.unlink(missing_ok=True)
    shutil.rmtree(a3m_dir, ignore_errors=True)

    report = {
        "timings_s": {
            "search_3q_s": round(dt_search, 3),
            "convert_short10_s": round(dt_conv_short, 3),
            "direct_result2msa_s": round(dt_r2m, 3),
            "direct_unpackdb_s": round(dt_unpack, 3),
            "direct_post_total_s": round(dt_r2m + dt_unpack, 3),
            "convert_long12_qaln_taln_s": round(dt_conv_long, 3),
            "tsv_fixed_proj_s": round(dt_proj, 3),
            "long_tsv_post_total_s": round(dt_conv_long + dt_proj, 3),
        },
        "per_query": per_query,
    }
    out_j = OUT_DIR / "direct_vs_tsv_same_resdb.json"
    out_j.write_text(json.dumps(report, indent=2) + "\n")
    print(f"\nTimings: {json.dumps(report['timings_s'])}")
    print(f"Saved: {out_j}")


if __name__ == "__main__":
    main()
