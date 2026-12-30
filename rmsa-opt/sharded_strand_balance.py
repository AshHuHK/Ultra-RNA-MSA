#!/usr/bin/env python3
"""100% exact parity-preserving sharded OpenMP 5-strand bin-packing for rnaalign (work_agy/exec88).

Eliminates the severe load imbalance caused by RnaAlign.cpp:477's `#pragma omp for schedule(dynamic, 5)`
across BOTH large batches (65q, 22 threads) and interactive single/small queries (n<=15, 4 threads),
with ZERO changes to riboseek, ZERO GPU VRAM, and 100% SHA-256 byte-exact parity after compareHits sort!

Usage (library):
    import sharded_strand_balance as ssb
    plan = ssb.prepare_sharded_inputs(qsplit_src, pref_src, qlen_by_strand, qsplit_dst, pref_dst, threads=22)
    # run riboseek rnaalign unchanged on (qsplit_dst, target, pref_dst, aln_sharded)
    ssb.unshard_and_sort(aln_sharded, plan, aln_out)

Key guarantees:
  1. Preserves strand parity (even -> even, odd -> odd) on every shard key.
  2. Never passes empty spacers to qsplit; RnaAlign.cpp:490 skips `*data == '\0'` in O(1).
  3. On single/small queries (n_active_strands <= 2 * threads), splits each strand into shards
     spaced across distinct 5-item OpenMP chunks so all threads work in parallel instead of 1 core!
  4. Re-sorts merged alignment lines per strand by exact Matcher::compareHits
     (eval asc, score desc, dbLen asc, dbKey asc) so downstream fast-offset & exports are 100% SHA-exact.
"""

from __future__ import annotations

import hashlib
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple


def load_db(prefix: Path) -> Dict[int, bytes]:
    prefix = Path(prefix)
    idx = {}
    with (prefix.parent / (prefix.name + ".index")).open() as fh:
        for line in fh:
            k, o, l = line.split("\t")
            idx[int(k)] = (int(o), int(l))
    shards = [prefix] if (prefix.exists() and prefix.stat().st_size > 0) else []
    if not shards:
        i = 0
        while (prefix.parent / f"{prefix.name}.{i}").exists():
            shards.append(prefix.parent / f"{prefix.name}.{i}")
            i += 1
    data = b"".join(s.read_bytes() for s in shards)
    return {k: data[o : o + l].rstrip(b"\x00") for k, (o, l) in idx.items()}


def write_db_map(prefix: Path, items: Dict[int, bytes], dbtype_src: Path) -> None:
    prefix = Path(prefix)
    off = 0
    idx_lines = []
    with prefix.open("wb") as df:
        for k in sorted(items):
            b = items[k]
            df.write(b + b"\x00")
            idx_lines.append(f"{k}\t{off}\t{len(b) + 1}\n")
            off += len(b) + 1
    (prefix.parent / (prefix.name + ".index")).write_text("".join(idx_lines))
    shutil.copyfile(str(dbtype_src) + ".dbtype", str(prefix) + ".dbtype")


def sort_aln_lines_exact(raw: bytes) -> bytes:
    """Exact mirror of Matcher::compareHits (eval asc, score desc, dbLen asc, dbKey asc)."""
    if not raw:
        return b""
    rows = []
    for ln in raw.splitlines(True):
        if not ln:
            continue
        ps = ln.split(b"\t")
        rows.append((float(ps[3]), -int(ps[1]), int(ps[9]), int(ps[0]), ln))
    rows.sort(key=lambda x: (x[0], x[1], x[2], x[3]))
    return b"".join(x[4] for x in rows)


def prepare_sharded_inputs(
    qsplit_src: Path,
    pref_src: Path,
    qlen_by_strand: Dict[int, int],
    qsplit_dst: Path,
    pref_dst: Path,
    threads: int = 22,
    chunk_size: int = 5,
    batch_target_chunks: int = 48,
    min_lines_to_shard: int = 64,
) -> Dict[int, List[Tuple[int, int]]]:
    """Build parity-preserving sharded & 5-strand-chunk-balanced DBs for rnaalign."""
    qs_db = load_db(qsplit_src)
    pf_db = load_db(pref_src)
    active_keys = sorted(k for k in qlen_by_strand if k in qs_db)

    # Small / interactive query mode (e.g. n=1..6 queries): ensure every thread gets its own 5-item OpenMP chunk!
    if len(active_keys) <= max(2, threads):
        n_sh_per_strand = max(1, (threads + max(1, len(active_keys)) - 1) // max(1, len(active_keys)))
        # Ensure at least 2 shards per strand when n_active_strands == 2 and threads >= 4
        if len(active_keys) == 2 and threads >= 4:
            n_sh_per_strand = max(2, threads // 2)
        n_sh_per_strand = min(8, n_sh_per_strand)

        qs_out: Dict[int, bytes] = {}
        pf_out: Dict[int, bytes] = {}
        mapping: Dict[int, List[Tuple[int, int]]] = {sk: [] for sk in active_keys}
        next_chunk = 0
        for sk in active_keys:
            ls = pf_db.get(sk, b"").splitlines(True)
            if len(ls) < min_lines_to_shard or n_sh_per_strand == 1:
                base = next_chunk * chunk_size
                nk = base if (base % 2 == sk % 2) else (base + 1)
                for idx in range(base, base + chunk_size):
                    pf_out[idx] = b""
                qs_out[nk] = qs_db[sk]
                pf_out[nk] = b"".join(ls)
                mapping[sk].append((0, nk))
                next_chunk += 1
            else:
                csz = (len(ls) + n_sh_per_strand - 1) // n_sh_per_strand
                for s in range(n_sh_per_strand):
                    sub = ls[s * csz : (s + 1) * csz]
                    if not sub:
                        continue
                    base = next_chunk * chunk_size
                    nk = base if (base % 2 == sk % 2) else (base + 1)
                    for idx in range(base, base + chunk_size):
                        pf_out[idx] = b""
                    qs_out[nk] = qs_db[sk]
                    pf_out[nk] = b"".join(sub)
                    mapping[sk].append((s, nk))
                    next_chunk += 1
        write_db_map(qsplit_dst, qs_out, qsplit_src)
        write_db_map(pref_dst, pf_out, pref_src)
        return mapping

    # Batch mode: split ONLY strands heavier than tot_w / batch_target_chunks, then greedy min-load pack across 5-strand chunks!
    lines_by_sk = {sk: pf_db.get(sk, b"").splitlines(True) for sk in active_keys}
    weights = {sk: qlen_by_strand[sk] * max(1, len(lines_by_sk[sk])) for sk in active_keys}
    tot_w = sum(weights.values())
    max_w = max(1, tot_w // max(threads, batch_target_chunks))

    shards: List[Tuple[int, int, int, bytes]] = []
    for sk in active_keys:
        ls = lines_by_sk[sk]
        w = weights[sk]
        if len(ls) >= min_lines_to_shard and w > max_w:
            n_sh = min(12, max(2, (w + max_w - 1) // max_w))
            csz = (len(ls) + n_sh - 1) // n_sh
            for s in range(n_sh):
                sub = ls[s * csz : (s + 1) * csz]
                if sub:
                    shards.append((sk, s, qlen_by_strand[sk] * len(sub), b"".join(sub)))
        else:
            shards.append((sk, 0, w, b"".join(ls)))

    n_even = sum(1 for x in shards if x[0] % 2 == 0)
    n_odd = len(shards) - n_even
    max_slots = max(2 * n_even, 2 * n_odd)
    n_chunks = max(1, (max_slots + chunk_size - 1) // chunk_size)
    even_slots = [[] for _ in range(n_chunks)]
    odd_slots = [[] for _ in range(n_chunks)]
    er, orr = n_even, n_odd
    for idx in range(max_slots):
        c = idx // chunk_size
        if idx % 2 == 0 and er > 0:
            even_slots[c].append(idx)
            er -= 1
        elif idx % 2 == 1 and orr > 0:
            odd_slots[c].append(idx)
            orr -= 1

    loads = [0] * n_chunks
    qs_out = {}
    pf_out = {i: b"" for i in range(max_slots)}
    mapping = {sk: [] for sk in active_keys}
    for sk, sidx, w, bdata in sorted(shards, key=lambda x: -x[2]):
        slots = even_slots if (sk % 2 == 0) else odd_slots
        best_c = min((c for c in range(n_chunks) if slots[c]), key=lambda c: loads[c])
        nk = slots[best_c].pop(0)
        assert (nk % 2) == (sk % 2)
        qs_out[nk] = qs_db[sk]
        pf_out[nk] = bdata
        mapping[sk].append((sidx, nk))
        loads[best_c] += w

    write_db_map(qsplit_dst, qs_out, qsplit_src)
    write_db_map(pref_dst, pf_out, pref_src)
    return mapping


def unshard_and_sort(
    aln_sharded: Path,
    mapping: Dict[int, List[Tuple[int, int]]],
    aln_out: Path,
    dbtype_src: Path | None = None,
) -> None:
    """Merge shards back to original strand keys with exact compareHits sort."""
    raw = load_db(aln_sharded)
    merged: Dict[int, bytes] = {}
    for sk, lst in mapping.items():
        if len(lst) == 1:
            merged[sk] = raw.get(lst[0][1], b"")
        else:
            lst_sorted = sorted(lst)
            merged[sk] = sort_aln_lines_exact(b"".join(raw.get(nk, b"") for _, nk in lst_sorted))
    write_db_map(aln_out, merged, dbtype_src or aln_sharded)


def selftest() -> None:
    ROOT = Path("/inspire/ssd/project/sais-lifescience/public/linzq_hzh/rmsa")
    sys.path.insert(0, str(ROOT / "work_codex1/exec79"))
    import core

    R = str(core.R)
    F2 = str(ROOT / "work_agy/exec86/fast_rmsa_io_v2")
    SIDE = str(ROOT / "work_agy/exec84/sideidx/native0")
    G = str(ROOT / "indexes/full_af3_c90/targetDB_gpu")
    SPLIT = str(ROOT / "work_codex1/exec83/d3/stmp/6355284502320648547/target_seqs_split")
    E87 = ROOT / "work_codex1/exec87/main1"
    TMP = Path(f"/tmp/ssb_selftest_{os.getpid()}")
    TMP.mkdir(parents=True, exist_ok=True)
    NTS = "18454351401"

    def sha(p: Path) -> str:
        return hashlib.sha256(p.read_bytes()).hexdigest()

    def base_flags(ev: str, thr: int, dbs: str = "0", realign: str = "0") -> List[str]:
        f = [
            "--sub-mat", "aa:dinuc.out,nucl:dinuc.out", "-a", "1", "--alignment-mode", "2", "--alignment-output-mode", "0",
            "--wrapped-scoring", "0", "-e", ev, "--min-seq-id", "0", "--min-aln-len", "0", "--seq-id-mode", "0",
            "--alt-ali", "0", "-c", "0", "--cov-mode", "0", "--max-seq-len", "10000", "--comp-bias-corr", "1",
            "--comp-bias-corr-scale", "1", "--max-rejected", "2147483647", "--max-accept", "2147483647",
            "--add-self-matches", "0", "--db-load-mode", "2", "--pca", "substitution:1.100,context:1.100",
            "--pcb", "substitution:1.800,context:1.800", "--score-bias", "0", "--realign", realign,
            "--gap-open", "aa:23,nucl:23", "--gap-extend", "aa:1,nucl:1", "--zdrop", "40",
            "--threads", str(thr), "--compressed", "0", "-v", "1", "--strand", "2", "--db-size", dbs, "--swipe", "1", "--gpu-sw", "0",
        ]
        if realign == "1":
            f += ["--realign-score-bias", "-0.2", "--realign-max-seqs", "2147483647"]
        return f

    try:
        # 1. Single-query L3 (q22_W2 align_p2 with subc2 reuse + 4-shard / 4 threads) -> exact off_p2_sub SHA!
        q22 = E87 / "q22_W2"
        qsub22 = load_db(q22 / "qsub")
        t0 = time.monotonic()
        mp22 = prepare_sharded_inputs(
            q22 / "p2_split", q22 / "remaining", {0: len(qsub22[0]), 1: len(qsub22[0])},
            TMP / "q22_qs", TMP / "q22_pf", threads=4,
        )
        subprocess.run(
            [R, "rnaalign", str(TMP / "q22_qs"), str(q22 / "subc2"), str(TMP / "q22_pf"), str(TMP / "q22_aln")]
            + base_flags("0.05", 4, NTS),
            env=dict(os.environ, CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="4"), check=True, capture_output=True,
        )
        unshard_and_sort(TMP / "q22_aln", mp22, TMP / "q22_aln_u")
        dt22 = time.monotonic() - t0
        subprocess.run(
            [F2, "fast-offset", str(q22 / "qsub"), str(q22 / "p2_split"), G, SPLIT, str(TMP / "q22_aln_u"), str(TMP / "q22_off"),
             "--sideidx", SIDE, "--riboseek", R, "--realign-query-db", str(q22 / "p2_strand"),
             "--threads", "4", "--io-threads", "4", "--scratch", str(TMP), "-e", "0.05"],
            env=dict(os.environ, CUDA_VISIBLE_DEVICES=""), check=True, capture_output=True,
        )
        assert sha(TMP / "q22_off") == sha(q22 / "off_p2_sub") and sha(TMP / "q22_off.index") == sha(q22 / "off_p2_sub.index")
        print(f"PASS L3 single q22 align_p2 (subc2+4sh): total={dt22:.3f}s (vs exec87 1.323s) OFF_SHA_EXACT=True")

        # 2. Batch 65q S_opt align0 (target_chunks=48, 22 threads) -> exact off0 SHA!
        sdir = E87 / "warm_ab_S_opt"
        qdb = load_db(sdir / "qDB")
        pf0 = load_db(sdir / "pref_0")
        t0 = time.monotonic()
        mp0 = prepare_sharded_inputs(
            sdir / "query_seqs_split", sdir / "pref_0", {sk: len(qdb[sk // 2]) for sk in pf0},
            TMP / "s0_qs", TMP / "s0_pf", threads=22, batch_target_chunks=48,
        )
        subprocess.run(
            [R, "rnaalign", str(TMP / "s0_qs"), SPLIT, str(TMP / "s0_pf"), str(TMP / "s0_aln")]
            + base_flags("0.001", 22, "0", "1"),
            env=dict(os.environ, CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="22"), check=True, capture_output=True,
        )
        unshard_and_sort(TMP / "s0_aln", mp0, TMP / "s0_aln_u")
        dt0 = time.monotonic() - t0
        subprocess.run(
            [F2, "fast-offset", str(sdir / "qDB"), str(sdir / "query_seqs_split"), G, SPLIT, str(TMP / "s0_aln_u"), str(TMP / "s0_off"),
             "--sideidx", SIDE, "--riboseek", R, "--realign-query-db", str(sdir / "query_strand"),
             "--threads", "8", "--io-threads", "8", "--scratch", str(TMP), "-e", "0.001"],
            env=dict(os.environ, CUDA_VISIBLE_DEVICES=""), check=True, capture_output=True,
        )
        assert sha(TMP / "s0_off") == sha(sdir / "off0") and sha(TMP / "s0_off.index") == sha(sdir / "off0.index")
        print(f"PASS 65q S_opt align0 (target_chunks=48): total={dt0:.3f}s (vs exec87 19.36s) OFF_SHA_EXACT=True")

        # 3. Batch 65q W2 align_p2 (32q, 64 strands, target_chunks=48, 22 threads) -> exact off_p2_sub SHA!
        wdir = E87 / "warm_ab_W2"
        qsub = load_db(wdir / "qsub")
        pfp = load_db(wdir / "remaining")
        t0 = time.monotonic()
        mpp = prepare_sharded_inputs(
            wdir / "p2_split", wdir / "remaining", {sk: len(qsub[sk // 2]) for sk in pfp},
            TMP / "wp_qs", TMP / "wp_pf", threads=22, batch_target_chunks=48,
        )
        subprocess.run(
            [R, "rnaalign", str(TMP / "wp_qs"), SPLIT, str(TMP / "wp_pf"), str(TMP / "wp_aln")]
            + base_flags("0.05", 22, "0", "0"),
            env=dict(os.environ, CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="22"), check=True, capture_output=True,
        )
        unshard_and_sort(TMP / "wp_aln", mpp, TMP / "wp_aln_u")
        dtp = time.monotonic() - t0
        subprocess.run(
            [F2, "fast-offset", str(wdir / "qsub"), str(wdir / "p2_split"), G, SPLIT, str(TMP / "wp_aln_u"), str(TMP / "wp_off"),
             "--sideidx", SIDE, "--riboseek", R, "--realign-query-db", str(wdir / "p2_strand"),
             "--threads", "8", "--io-threads", "8", "--scratch", str(TMP), "-e", "0.05"],
            env=dict(os.environ, CUDA_VISIBLE_DEVICES=""), check=True, capture_output=True,
        )
        assert sha(TMP / "wp_off") == sha(wdir / "off_p2_sub") and sha(TMP / "wp_off.index") == sha(wdir / "off_p2_sub.index")
        print(f"PASS 65q W2 align_p2 (target_chunks=48): total={dtp:.3f}s (vs exec87 9.82s) OFF_SHA_EXACT=True")
        print("SHARDED_STRAND_BALANCE_SELFTEST_ALL_PASS")
    finally:
        shutil.rmtree(TMP, ignore_errors=True)


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        selftest()
    else:
        print("Run with --selftest to verify 100% SHA-256 parity on exec87 L3 & 65q batches.")
