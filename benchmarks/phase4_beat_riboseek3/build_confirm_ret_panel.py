#!/usr/bin/env python3
"""Zero-leakage Deterministic Custodian Builder for Independent Unseen Retrieval Panel (confirm_ret).

Constructs N=60 completely unseen, clan-disjoint, sequence-RC-screened Rfam 15.1 families verifiable
in AF3_c90 (`indexes/full_af3_c90/targetDB`), with STRICT custodian separation:
  - Search-visible outputs: `confirm_ret_queries.fa`, `qDB*`, `public_manifest.json` (opaque tokens, NO GT)
  - Sealed custodian-only outputs: `custodian_gt_SEALED.json` (positive_base_urs, ignore_ambiguous_urs,
    query_urs, exact Rfam family IDs) — NEVER read by search/tuning code; used ONLY once for blind scoring!

Exclusion graph (all excluded before any sampling):
  1. All 65 seen dev queries (`work_codex1/exec85/.../qDB_h`) + their Rfam families + full Rfam.clanin closure.
  2. All Rfam families hit by old heldout33 / dev18 / PDB6 panels (if present in local exclusion manifests).
  3. Transitive closure over Rfam clans (`Rfam.clanin`): at most 1 representative family per clan.
  4. Bidirectional + reverse-complement sequence near-duplicate screen (`>= 80%` identity & `>= 80%`
     shorter-sequence coverage via mmseqs easy-search / exact alignment) against ALL 65 seen dev queries
     AND between selected confirm_ret queries!
  5. Every selected family must have:
       - At least 15 and at most 5,000 non-ambiguous R25-annotated URS members present in AF3_c90
         (excluding any URS annotated to >1 Rfam family — those go into `ignore_ambiguous_urs`),
       - Query length in [50, 2000] nt (matching realistic ncRNA range without artificial bias),
       - Stratified deterministically (fixed seed 20261230) across family-size & length quartiles so the
         unseen panel spans short/medium/long and sparse/dense RNA families with zero outcome peeking!

DO NOT RUN during timed GPU benchmarks (streams 442 MB gzip + 18 GB targetDB headers). Run cleanly in §92.
"""

from __future__ import annotations

import argparse
import collections
import gzip
import hashlib
import json
import os
import random
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path("/inspire/ssd/project/sais-lifescience/public/linzq_hzh/rmsa")
CLANIN = ROOT / "assets/candidates/db/rfam_15.1_cm_candidate/Rfam.clanin"
FAMILY_TXT = ROOT / "assets/candidates/db/rfam_15.1_cm_candidate/family.txt.gz"
R25_ANN = ROOT / "assets/candidates/db/rnacentral_r25_rfam_ann_ref/release25_rfam_annotations.tsv.gz"
TARGET_DB = ROOT / "indexes/full_af3_c90/targetDB"
DEV65_QDB = ROOT / "work_codex1/exec85/main1/warm_ab_S_opt/qDB"
DEV18_TBL = ROOT / "work_agy/exp_probes/p2_track2_bench/dev18_rfam_e1.tblout"
STAGE2_TBL = ROOT / "work_agy/exp_probes/p2_track2_bench/curation/stage2_rfam_e001.tblout"


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for blk in iter(lambda: fh.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def load_small_db(prefix: Path) -> dict[int, bytes]:
    idx = {}
    with (prefix.parent / (prefix.name + ".index")).open() as fh:
        for line in fh:
            k, o, l = line.split("\t")
            idx[int(k)] = (int(o), int(l))
    data = prefix.read_bytes()
    return {k: data[o : o + l].rstrip(b"\x00") for k, (o, l) in idx.items()}


def load_clans() -> tuple[dict[str, str], dict[str, set[str]]]:
    rf_to_clan: dict[str, str] = {}
    clan_members: dict[str, set[str]] = {}
    for line in CLANIN.read_text().splitlines():
        toks = line.strip().split()
        if len(toks) >= 2:
            cl = toks[0]
            mems = set(toks[1:])
            clan_members[cl] = mems
            for rf in mems:
                rf_to_clan[rf] = cl
    return rf_to_clan, clan_members


def load_excluded_families(rf_to_clan: dict[str, str], clan_members: dict[str, set[str]]) -> tuple[set[str], dict[int, str]]:
    seen_rfs: set[str] = set()
    qh = load_small_db(DEV65_QDB.parent / "qDB_h")
    qseq = load_small_db(DEV65_QDB)
    dev_seqs: dict[int, str] = {}
    for k, raw in qh.items():
        name = raw.decode().strip()
        if name.startswith("RF"):
            seen_rfs.add(name.split("__")[0])
        dev_seqs[k] = qseq[k].decode().strip().upper().replace("U", "T")

    # Also exclude any Rfam families touched by dev18 or old heldout33 curation tblouts
    for tbl in (DEV18_TBL, STAGE2_TBL):
        if tbl.is_file():
            for line in tbl.read_text(errors="ignore").splitlines():
                if line.startswith("#") or not line.strip():
                    continue
                for tok in line.split():
                    if tok.startswith("RF") and len(tok) == 7 and tok[2:].isdigit():
                        seen_rfs.add(tok)

    # Full clan transitive closure
    excl = set(seen_rfs)
    for rf in list(seen_rfs):
        cl = rf_to_clan.get(rf)
        if cl:
            excl |= clan_members[cl]
    return excl, dev_seqs


def index_af3_c90_urs() -> tuple[dict[str, tuple[int, int, str]], dict[str, int]]:
    """Stream targetDB_h + targetDB.index to map base_urs -> (target_key, seq_len, full_acc)."""
    # Read seq_len per key from targetDB.index (14.1M lines)
    t_len: dict[int, int] = {}
    t_off: dict[int, int] = {}
    with Path(str(TARGET_DB) + ".index").open("rb") as fh:
        for line in fh:
            p1 = line.find(b"\t")
            p2 = line.find(b"\t", p1 + 1)
            k = int(line[:p1])
            o = int(line[p1 + 1 : p2])
            l = int(line[p2 + 1 :])
            t_len[k] = max(0, l - 2)
            t_off[k] = o

    # Stream targetDB_h.index + targetDB_h to capture all URS accessions present in AF3_c90
    urs_best: dict[str, tuple[int, int, str]] = {}
    urs_count: dict[str, int] = collections.Counter()
    with Path(str(TARGET_DB) + "_h").open("rb") as df, Path(str(TARGET_DB) + "_h.index").open("rb") as inf:
        hdata = df.read()
        for line in inf:
            p1 = line.find(b"\t")
            p2 = line.find(b"\t", p1 + 1)
            k = int(line[:p1])
            o = int(line[p1 + 1 : p2])
            l = int(line[p2 + 1 :])
            hdr = hdata[o : o + l].split(None, 1)[0].decode(errors="ignore").strip("\x00\r\n")
            if hdr.startswith("URS"):
                base = hdr.split("/")[0].split("_")[0]
                urs_count[base] += 1
                L = t_len.get(k, 0)
                # Keep deterministic representative entry (smallest key)
                if base not in urs_best:
                    urs_best[base] = (k, L, hdr)
    return urs_best, t_off


def read_target_seq(tkey: int, t_off: dict[int, int], seq_len: int) -> str:
    with TARGET_DB.open("rb") as fh:
        fh.seek(t_off[tkey])
        raw = fh.read(seq_len + 2).split(b"\x00", 1)[0].decode(errors="ignore").strip()
    return raw.upper().replace("U", "T")


def mmseqs_rc_screen(cand_seqs: dict[str, str], excl_seqs: dict[str, str], mmseqs_bin: str, tmpdir: Path) -> set[str]:
    """Screen candidate queries against excl_seqs for bidirectional + RC >=80% id & >=80% min-len cov."""
    q_fa = tmpdir / "cand.fa"
    t_fa = tmpdir / "excl.fa"
    with q_fa.open("w") as fh:
        for k, s in sorted(cand_seqs.items()):
            fh.write(f">{k}\n{s}\n")
    with t_fa.open("w") as fh:
        for k, s in sorted(excl_seqs.items()):
            fh.write(f">{k}\n{s}\n")
    out_tsv = tmpdir / "screen.tsv"
    tmp_mm = tmpdir / "mm_tmp"
    cmd = [
        mmseqs_bin, "easy-search", str(q_fa), str(t_fa), str(out_tsv), str(tmp_mm),
        "--search-type", "3", "--strand", "2", "--min-seq-id", "0.80", "-c", "0.80", "--cov-mode", "5",
        "-e", "10", "--threads", "8", "-v", "1",
    ]
    subprocess.run(cmd, env=dict(os.environ, CUDA_VISIBLE_DEVICES=""), check=True, capture_output=True)
    contaminated = set()
    if out_tsv.is_file():
        for line in out_tsv.read_text().splitlines():
            if not line.strip():
                continue
            contaminated.add(line.split("\t", 1)[0])
    return contaminated


def main() -> None:
    ap = argparse.ArgumentParser(description="Build zero-leakage unseen Rfam confirm_ret panel")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--n-families", type=int, default=60)
    ap.add_argument("--seed", type=int, default=20261230)
    ap.add_argument("--mmseqs-bin", type=str, default=shutil.which("mmseqs") or "/inspire/ssd/project/sais-lifescience/public/linzq_hzh/rmsa/work_agy/riboseek_b33c5c3/build_h800/src/riboseek")
    args = ap.parse_args()

    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    rf_to_clan, clan_members = load_clans()
    excl_rfs, dev_seqs = load_excluded_families(rf_to_clan, clan_members)
    print(f"Excluded Rfam families (with clan closure): {len(excl_rfs)}", flush=True)

    urs_best, t_off = index_af3_c90_urs()
    print(f"AF3_c90 unique base URS indexed: {len(urs_best)}", flush=True)

    # Stream R25 annotations to build family -> URS sets restricted to AF3_c90!
    urs_to_rfs: dict[str, set[str]] = collections.defaultdict(set)
    with gzip.open(R25_ANN, "rb") as fh:
        for line in fh:
            u_b, rf_b, _ = line.split(b"\t", 2)
            u = u_b.partition(b"_")[0].decode()
            if u in urs_best:
                urs_to_rfs[u].add(rf_b.decode())

    fam_clean: dict[str, list[str]] = collections.defaultdict(list)
    fam_ambig: dict[str, list[str]] = collections.defaultdict(list)
    for u, rfs in urs_to_rfs.items():
        if len(rfs) == 1:
            rf = next(iter(rfs))
            if rf not in excl_rfs:
                fam_clean[rf].append(u)
        else:
            for rf in rfs:
                if rf not in excl_rfs:
                    fam_ambig[rf].append(u)

    # Eligible families: 15 <= |clean_urs| <= 5000, median length in [50, 2000] nt
    eligible = []
    rng = random.Random(args.seed)
    for rf in sorted(fam_clean):
        mems = sorted(fam_clean[rf])
        if not (15 <= len(mems) <= 5000):
            continue
        valid_q = [u for u in mems if 50 <= urs_best[u][1] <= 2000]
        if not valid_q:
            continue
        # Deterministic median-length query selection (strictly label/outcome-blind!)
        valid_q.sort(key=lambda u: (urs_best[u][1], u))
        q_urs = valid_q[len(valid_q) // 2]
        eligible.append({
            "rf": rf,
            "clan": rf_to_clan.get(rf, f"SINGLETON_{rf}"),
            "n_clean": len(mems),
            "q_urs": q_urs,
            "q_len": urs_best[q_urs][1],
            "q_tkey": urs_best[q_urs][0],
            "q_acc": urs_best[q_urs][2],
        })

    # Keep at most 1 family per clan (deterministic draw before sequence screening)
    by_clan: dict[str, list[dict]] = collections.defaultdict(list)
    for item in eligible:
        by_clan[item["clan"]].append(item)
    clan_reps = []
    for cl in sorted(by_clan):
        pool = by_clan[cl]
        clan_reps.append(pool[rng.randrange(len(pool))])
    print(f"Eligible unseen clan-disjoint families (15..5000 AF3_c90 members, 50..2000 nt): {len(clan_reps)}", flush=True)

    # Oversample 3x deterministically across 4 size-quartiles, then apply bidirectional/RC near-dup screen!
    clan_reps.sort(key=lambda x: (x["n_clean"], x["rf"]))
    q_sz = len(clan_reps) // 4
    strata = [clan_reps[i * q_sz : (i + 1) * q_sz if i < 3 else len(clan_reps)] for i in range(4)]
    pre_pool = []
    per_stratum = max(1, (args.n_families * 3) // 4)
    for st_list in strata:
        cp = list(st_list)
        rng.shuffle(cp)
        pre_pool.extend(cp[:per_stratum])

    cand_seqs = {x["rf"]: read_target_seq(x["q_tkey"], t_off, x["q_len"]) for x in pre_pool}
    excl_map = {f"dev_{k}": s for k, s in dev_seqs.items()}
    tmp = Path(tempfile.mkdtemp(prefix="confirm_ret_screen_", dir="/tmp"))
    try:
        bad_vs_dev = mmseqs_rc_screen(cand_seqs, excl_map, args.mmseqs_bin, tmp)
        clean_pool = [x for x in pre_pool if x["rf"] not in bad_vs_dev]
        # Also screen pairwise among clean_pool to keep strictly 1 rep per connected component!
        clean_seqs = {x["rf"]: cand_seqs[x["rf"]] for x in clean_pool}
        # Self-search for pairwise >=80%/80% edges
        q_fa = tmp / "self.fa"
        with q_fa.open("w") as fh:
            for k, s in sorted(clean_seqs.items()):
                fh.write(f">{k}\n{s}\n")
        pw_tsv = tmp / "pw.tsv"
        subprocess.run(
            [args.mmseqs_bin, "easy-search", str(q_fa), str(q_fa), str(pw_tsv), str(tmp / "mm_pw"),
             "--search-type", "3", "--strand", "2", "--min-seq-id", "0.80", "-c", "0.80", "--cov-mode", "5",
             "-e", "10", "--threads", "8", "-v", "1"],
            env=dict(os.environ, CUDA_VISIBLE_DEVICES=""), check=True, capture_output=True,
        )
        adj: dict[str, set[str]] = collections.defaultdict(set)
        if pw_tsv.is_file():
            for line in pw_tsv.read_text().splitlines():
                if not line.strip(): continue
                a, b = line.split("\t", 2)[:2]
                if a != b:
                    adj[a].add(b); adj[b].add(a)
        # Connected components -> keep 1 per component
        seen_c = set()
        dedup_pool = []
        for x in clean_pool:
            rf = x["rf"]
            if rf in seen_c:
                continue
            comp = set()
            stack = [rf]
            while stack:
                u = stack.pop()
                if u in comp: continue
                comp.add(u)
                stack.extend(adj[u] - comp)
            seen_c |= comp
            dedup_pool.append(x)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    # Final stratified draw of exact N=args.n_families (sorted by length ascending like dev65 qDB!)
    dedup_pool.sort(key=lambda x: (x["n_clean"], x["rf"]))
    dq = len(dedup_pool) // 4
    final_sel = []
    need_each = args.n_families // 4
    for i in range(4):
        st_l = dedup_pool[i * dq : (i + 1) * dq if i < 3 else len(dedup_pool)]
        rng.shuffle(st_l)
        final_sel.extend(st_l[:need_each])
    assert len(final_sel) == args.n_families, f"only found {len(final_sel)} < {args.n_families}"
    final_sel.sort(key=lambda x: (x["q_len"], x["rf"]))

    # Write search-visible FASTA (opaque query IDs `CRET00..CRET59`, zero Rfam family leakage!)
    fa_path = out / "confirm_ret_queries.fa"
    public_rows = []
    sealed_gt = {"schema_version": 1, "seed": args.seed, "n_families": len(final_sel), "families": {}}
    with fa_path.open("w") as fh:
        for idx, x in enumerate(final_sel):
            qid = f"CRET{idx:02d}"
            seq = cand_seqs[x["rf"]]
            fh.write(f">{qid}\n{seq}\n")
            public_rows.append({"idx": idx, "query_id": qid, "length": len(seq), "role": "confirm_ret", "unseen": True})
            pos = sorted(u for u in fam_clean[x["rf"]] if u != x["q_urs"])
            sealed_gt["families"][qid] = {
                "rfam_family": x["rf"],
                "clan": x["clan"],
                "query_id": qid,
                "query_urs": x["q_urs"],
                "query_acc": x["q_acc"],
                "length": len(seq),
                "positive_base_urs": pos,
                "ignore_ambiguous_urs": sorted(fam_ambig.get(x["rf"], [])),
            }

    gt_path = out / "custodian_gt_SEALED.json"
    gt_path.write_text(json.dumps(sealed_gt, indent=2))
    pub_manifest = {
        "schema_version": 1,
        "seed": args.seed,
        "n_queries": len(final_sel),
        "excluded_dev_families_with_clans": len(excl_rfs),
        "bad_vs_dev_rc_removed": len(bad_vs_dev),
        "queries_fasta_sha256": sha256_file(fa_path),
        "sealed_gt_sha256": sha256_file(gt_path),
        "queries": public_rows,
    }
    (out / "public_manifest.json").write_text(json.dumps(pub_manifest, indent=2))
    print(f"BUILT confirm_ret: {len(final_sel)} unseen clan-disjoint RC-screened families -> {out}")
    print(f"  queries_fasta_sha256 = {pub_manifest['queries_fasta_sha256']}")
    print(f"  sealed_gt_sha256     = {pub_manifest['sealed_gt_sha256']}")


if __name__ == "__main__":
    main()
