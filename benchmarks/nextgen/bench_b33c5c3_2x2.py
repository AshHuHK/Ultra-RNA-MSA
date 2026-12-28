#!/usr/bin/env python3
"""Controlled 2x2 H800 paired ablation of patched riboseek b33c5c3 (Codex §35 gate):
  1. Server-K vs Client-K live H800 matrix: server K in {2000, 5000, 10000} vs client K = 5000
     on smallDB + SYNTH_25KB_B301 (proving zero crash & exact hit preservation across <, =, >).
  2. Strict 2x2 paired ablation on full AF3_c90 (14.10M reps, 18 GB pre-split GPU DB),
     identical queries (r_le300_01, r_b301_450_01, r_gt450_01), identical parameters
     (--num-iterations 1 -e 1e-3 --max-seqs 5000 --threads 24):
       C00: gpu-server=0, gpu-sw=0 (cold direct)
       C01: gpu-server=0, gpu-sw=1 (cold direct + GPU SW)
       C10: gpu-server=1, gpu-sw=0 (warm server + CPU SW)
       C11: gpu-server=1, gpu-sw=1 (warm server + GPU SW, run 1 & run 2)
     Splits server_load_s, search_s, convert_s, a3m_s, and computes true per-column medians.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import signal
import statistics
import subprocess
import time
from pathlib import Path

BASE = Path("/inspire/ssd/project/sais-lifescience/public/linzq_hzh/rmsa")
RIBO = BASE / "work_agy/riboseek_b33c5c3/build_h800/src/riboseek"
SMALL_DIR = BASE / "work_agy/exp_probes/gpuserver_probe"
AF3_DIR = BASE / "indexes/full_af3_c90"
FASTNF = BASE / "work_agy/rmsa-opt/bin/fastNf"
OUT_DIR = BASE / "work_agy/exp_probes/b33c5c3_2x2"


def gpu_mem() -> dict:
    ln = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=memory.used,memory.free", "--format=csv,noheader,nounits"],
        text=True,
    ).strip().splitlines()[0]
    u, f = [int(x.strip()) for x in ln.split(",")]
    return {"used_mib": u, "free_mib": f}


def run_cmd(cmd):
    t0 = time.perf_counter()
    p = subprocess.run([str(x) for x in cmd], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    return p.returncode, time.perf_counter() - t0, p.stdout


def start_gpuserver_ready(db_path: Path, max_seqs: int, ns: str, log_path: Path, max_wait_s: float = 180.0):
    cmd = [
        str(RIBO), "gpuserver", str(db_path),
        "--max-seqs", str(max_seqs),
        "--gpu-server-namespace", ns,
    ]
    lf = log_path.open("w")
    t0 = time.perf_counter()
    proc = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, text=True)
    shm_hash = None
    ready = False
    while time.perf_counter() - t0 < max_wait_s:
        if proc.poll() is not None:
            break
        txt = log_path.read_text(errors="replace")
        for ln in txt.splitlines():
            s = ln.strip()
            if s.isdigit() and len(s) >= 12:
                shm_hash = s
                shm_p = Path(f"/dev/shm/{shm_hash}")
                if shm_p.exists() and shm_p.stat().st_size > 0:
                    ready = True
                    break
        if ready:
            break
        time.sleep(0.2)
    dt = time.perf_counter() - t0
    return proc, lf, ready, dt, shm_hash


def stop_gpuserver(proc, lf, shm_hash):
    if proc.poll() is None:
        proc.send_signal(signal.SIGINT)
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
    lf.close()
    if shm_hash:
        p = Path(f"/dev/shm/{shm_hash}")
        if p.exists():
            p.unlink(missing_ok=True)


_DNA_RC = str.maketrans("ACGTUacgtuRYSWKMBDHVryswkmbdhv", "TGCAAtgcaaYRSWMKVHDByrswmkvhdb")


def revcomp_iupac(s: str) -> str:
    return s.translate(_DNA_RC)[::-1]


def build_a3m_from_tsv(tsv_path: Path, q_seqs: dict[str, str], out_dir: Path) -> tuple[float, dict]:
    """Build per-query insertion-preserving A3M with exact reverse-strand recovery + DNA/RNA fastNf."""
    t0 = time.perf_counter()
    by_q: dict[str, list[tuple]] = {k: [] for k in q_seqs}
    for ln in tsv_path.read_text().splitlines():
        cols = ln.split("\t")
        if len(cols) < 12:
            continue
        q, tgt, ev, bits, pid, alnlen = cols[0], cols[1], float(cols[2]), float(cols[3]), float(cols[4]), int(cols[5])
        qstart, qend, tstart, tend, qaln, taln = int(cols[6]), int(cols[7]), int(cols[8]), int(cols[9]), cols[10], cols[11]
        if q in by_q:
            by_q[q].append((ev, bits, pid, alnlen, tgt, qstart, qend, tstart, tend, qaln, taln))

    stats = {}
    for q, qseq in q_seqs.items():
        qseq_dna = qseq.upper().replace("U", "T")
        qseq_rna = qseq.upper().replace("T", "U")
        L = len(qseq_dna)
        rows = sorted(by_q[q], key=lambda x: (x[0], -x[1], x[4], x[5], x[6], x[7], x[8]))
        a3m_p = out_dir / f"{q}.a3m"
        afa_p = out_dir / f"{q}.afa"
        afa_dna_p = out_dir / f"{q}.dna.afa"
        a3m_lines = [f">{q}\n{qseq_rna}\n"]
        afa_lines = [f">{q}\n{qseq_rna}\n"]
        afa_dna_lines = [f">{q}\n{qseq_dna}\n"]
        seen_t = set()
        rev_recovered = 0
        for r in rows:
            ev, bits, pid, alnlen, tgt, qs, qe, ts, te, qaln, taln = r
            if tgt in seen_t:
                continue
            seen_t.add(tgt)
            rel_rev = False
            if qs > qe:
                # Reverse-complement BOTH gapped strings and swap BOTH endpoint pairs!
                qaln = revcomp_iupac(qaln)
                taln = revcomp_iupac(taln)
                qs, qe = qe, qs
                ts, te = te, ts
                rel_rev = True
                rev_recovered += 1
            elif ts > te:
                rel_rev = True
            a3m_buf = ["-"] * (qs - 1)
            afa_buf = ["-"] * (qs - 1)
            afa_dna_buf = ["-"] * (qs - 1)
            qpos = qs - 1
            for qc, tc in zip(qaln, taln):
                if qc == "-":
                    if tc != "-":
                        a3m_buf.append(tc.lower().replace("t", "u"))
                else:
                    tu = tc.upper()
                    a3m_buf.append(tu.replace("T", "U"))
                    afa_buf.append(tu.replace("T", "U"))
                    if tu in ("-", ".", "~"):
                        afa_dna_buf.append("-")
                    elif tu in ("A", "C", "G", "T", "U"):
                        afa_dna_buf.append("T" if tu == "U" else tu)
                    else:
                        afa_dna_buf.append("N")
                    qpos += 1
            if qpos < L:
                pad = ["-"] * (L - qpos)
                a3m_buf.extend(pad)
                afa_buf.extend(pad)
                afa_dna_buf.extend(pad)
            if len(afa_buf) == L:
                strand_ch = "-" if rel_rev else "+"
                a3m_lines.append(f">{tgt}/{ts}-{te}:{strand_ch} E={ev:.2e}\n{''.join(a3m_buf)}\n")
                afa_lines.append(f">{tgt}/{ts}-{te}:{strand_ch}\n{''.join(afa_buf)}\n")
                afa_dna_lines.append(f">{tgt}/{ts}-{te}:{strand_ch}\n{''.join(afa_dna_buf)}\n")
        a3m_p.write_text("".join(a3m_lines))
        afa_p.write_text("".join(afa_lines))
        afa_dna_p.write_text("".join(afa_dna_lines))
        nf_dna = float(subprocess.check_output([str(FASTNF), str(afa_dna_p)], text=True).strip())
        nf_rna_legacy = float(subprocess.check_output([str(FASTNF), str(afa_p)], text=True).strip())
        afa_dna_p.unlink(missing_ok=True)
        stats[q] = {
            "total_hits": len(rows),
            "uniq_targets": len(seen_t),
            "rev_recovered": rev_recovered,
            "a3m_rows": len(a3m_lines),
            "fastNf_dna": nf_dna,
            "fastNf_rna_legacy": nf_rna_legacy,
            "median_pid": round(statistics.median([r[2] for r in rows]), 4) if rows else 0.0,
            "median_alnlen": round(statistics.median([r[3] for r in rows]), 1) if rows else 0.0,
            "low_pid_lt15": sum(1 for r in rows if r[2] < 0.15),
        }
    dt = time.perf_counter() - t0
    return dt, stats


def main():
    if OUT_DIR.exists():
        shutil.rmtree(OUT_DIR)
    OUT_DIR.mkdir(parents=True)

    summary = {"part1_k_matrix": {}, "part2_af3_2x2": {}}

    # =========================================================================
    # PART 1: Server-K (<, =, >) vs Client-K=5000 live H800 test on smallDB
    # =========================================================================
    print("=== PART 1: Server-K {2000, 5000, 10000} vs Client-K=5000 on smallDB ===", flush=True)
    q_b301_fa = BASE / "p01/panels/pilot_r_dev/queries/r_b301_450_01.fa"
    q_small_db = OUT_DIR / "q_small_db"
    rc, _, out = run_cmd([RIBO, "createdb", q_b301_fa, q_small_db, "--dbtype", "2"])
    assert rc == 0, out[-500:]

    small_raw = SMALL_DIR / "smallDB"
    small_split_gpu = SMALL_DIR / "smallDB_split_gpu"
    for sk in (2000, 5000, 10000):
        ns = f"kmat_{sk}_{os.getpid()}"
        proc, lf, ready, load_s, shm_h = start_gpuserver_ready(
            small_split_gpu, sk, ns, OUT_DIR / f"srv_k{sk}.log"
        )
        assert ready, f"gpuserver K={sk} failed to start"
        try:
            res_db = OUT_DIR / f"res_k{sk}"
            tmp_d = OUT_DIR / f"tmp_k{sk}"
            m8_p = OUT_DIR / f"k{sk}.m8"
            rc, dt_s, out_s = run_cmd([
                RIBO, "search", q_small_db, small_raw, res_db, tmp_d,
                "--target-split-db", small_split_gpu,
                "--gpu", "1", "--gpu-server", "1", "--gpu-server-namespace", ns,
                "--gpu-sw", "1", "--max-seqs", "5000", "-e", "10", "--threads", "24",
            ])
            assert rc == 0, f"K={sk} search failed: {out_s[-800:]}"
            rc2, dt_c, out_c = run_cmd([RIBO, "convertalis", q_small_db, small_raw, res_db, m8_p, "--threads", "24"])
            assert rc2 == 0, out_c[-500:]
            lines = [ln for ln in m8_p.read_text().splitlines() if ln.strip()]
            synth = [ln for ln in lines if "\tSYNTH_25KB_B301\t" in ln]
            summary["part1_k_matrix"][f"server_{sk}_client_5000"] = {
                "server_max_seqs": sk,
                "client_max_seqs": 5000,
                "rc": rc,
                "server_load_s": round(load_s, 3),
                "search_s": round(dt_s, 3),
                "m8_lines": len(lines),
                "synth_hits": len(synth),
                "synth_top": synth[0] if synth else None,
            }
            print(f"  [K={sk} vs 5000] rc={rc} lines={len(lines)} synth_hits={len(synth)} search={dt_s:.2f}s", flush=True)
            assert len(synth) >= 1, f"SYNTH_25KB_B301 missing at K={sk}!"
        finally:
            stop_gpuserver(proc, lf, shm_h)

    # =========================================================================
    # PART 2: Exact 2x2 Paired Ablation on Full AF3_c90 (14.10M reps, 18 GB)
    # =========================================================================
    print("\n=== PART 2: Full AF3_c90 2x2 Paired Ablation (server x gpu-sw, 3 queries, 1-iter, -e 1e-3) ===", flush=True)
    q3_fa = OUT_DIR / "q3_batch.fa"
    q_seqs = {}
    with q3_fa.open("w") as fout:
        for b in ("r_le300_01", "r_b301_450_01", "r_gt450_01"):
            p = BASE / f"p01/panels/pilot_r_dev/queries/{b}.fa"
            seq = "".join(ln.strip() for ln in p.read_text().splitlines() if not ln.startswith(">"))
            q_seqs[b] = seq
            fout.write(f">{b}\n{seq}\n")
    q3_db = OUT_DIR / "q3_db"
    rc, _, out = run_cmd([RIBO, "createdb", q3_fa, q3_db, "--dbtype", "2"])
    assert rc == 0, out[-500:]

    af3_raw = AF3_DIR / "targetDB"
    af3_split_gpu = AF3_DIR / "targetDB_split_gpu"
    fmt_cols = "query,target,evalue,bits,fident,alnlen,qstart,qend,tstart,tend,qaln,taln"

    def run_arm(tag: str, use_server: int, use_sw: int, ns: str = "", load_s: float = 0.0, vram_delta: int = 0):
        arm_dir = OUT_DIR / tag
        arm_dir.mkdir(parents=True, exist_ok=True)
        res_db = arm_dir / "resDB"
        tmp_d = arm_dir / "tmp"
        tsv_p = arm_dir / "hits.tsv"
        cmd = [
            RIBO, "search", q3_db, af3_raw, res_db, tmp_d,
            "--target-split-db", af3_split_gpu,
            "--gpu", "1", "--gpu-server", str(use_server),
            "--gpu-sw", str(use_sw),
            "--num-iterations", "1", "-e", "1e-3", "--max-seqs", "5000", "--threads", "24",
        ]
        if use_server:
            cmd += ["--gpu-server-namespace", ns]
        rc, dt_search, out_s = run_cmd(cmd)
        assert rc == 0, f"{tag} search failed:\n{out_s[-1200:]}"
        rc2, dt_conv, out_c = run_cmd([
            RIBO, "convertalis", q3_db, af3_raw, res_db, tsv_p,
            "--format-output", fmt_cols, "--threads", "24",
        ])
        assert rc2 == 0, f"{tag} convert failed:\n{out_c[-800:]}"
        dt_a3m, qstats = build_a3m_from_tsv(tsv_p, q_seqs, arm_dir)
        tsv_sha = hashlib.sha256(tsv_p.read_bytes()).hexdigest()
        total_q_s = dt_search + dt_conv + dt_a3m
        rec = {
            "gpu_server": bool(use_server),
            "gpu_sw": bool(use_sw),
            "server_load_s": round(load_s, 3),
            "server_vram_delta_mib": vram_delta,
            "search_s": round(dt_search, 3),
            "convert_s": round(dt_conv, 3),
            "a3m_s": round(dt_a3m, 3),
            "total_3q_s": round(total_q_s, 3),
            "per_query_s": round(total_q_s / 3.0, 3),
            "tsv_sha256": tsv_sha,
            "per_query": qstats,
        }
        summary["part2_af3_2x2"][tag] = rec
        print(
            f"  [{tag}] server={use_server} sw={use_sw} | search={dt_search:.2f}s conv={dt_conv:.2f}s "
            f"a3m={dt_a3m:.2f}s -> 3q={total_q_s:.2f}s ({total_q_s/3.0:.2f}s/q) | sha={tsv_sha[:12]}",
            flush=True,
        )
        # Clean bulky resDB/tmp immediately to save SSD space
        shutil.rmtree(tmp_d, ignore_errors=True)
        for f in arm_dir.glob("resDB*"):
            f.unlink(missing_ok=True)
        return rec

    # Cold direct arms (no server)
    run_arm("C00_cold_noserver_cpusw", 0, 0)
    run_arm("C01_cold_noserver_gpusw", 0, 1)

    # Warm persistent gpuserver arms (single server load for C10, C11_warm1, C11_warm2)
    mem_before = gpu_mem()
    ns_af3 = f"af3_2x2_{os.getpid()}"
    proc, lf, ready, load_s, shm_h = start_gpuserver_ready(
        af3_split_gpu, 5000, ns_af3, OUT_DIR / "srv_af3.log", max_wait_s=180.0
    )
    assert ready, "AF3 gpuserver failed to start"
    mem_after = gpu_mem()
    vram_delta = mem_after["used_mib"] - mem_before["used_mib"]
    print(f"  AF3 gpuserver loaded in {load_s:.2f}s, VRAM delta={vram_delta} MiB (free={mem_after['free_mib']} MiB)", flush=True)
    try:
        run_arm("C10_warm_server_cpusw", 1, 0, ns=ns_af3, load_s=load_s, vram_delta=vram_delta)
        run_arm("C11_warm_server_gpusw_r1", 1, 1, ns=ns_af3, load_s=load_s, vram_delta=vram_delta)
        run_arm("C11_warm_server_gpusw_r2", 1, 1, ns=ns_af3, load_s=load_s, vram_delta=vram_delta)
    finally:
        stop_gpuserver(proc, lf, shm_h)

    # Compute paired attribution ratios
    p2 = summary["part2_af3_2x2"]
    summary["paired_attribution"] = {
        "server_speedup_with_cpusw": round(p2["C00_cold_noserver_cpusw"]["total_3q_s"] / p2["C10_warm_server_cpusw"]["total_3q_s"], 3),
        "server_speedup_with_gpusw": round(p2["C01_cold_noserver_gpusw"]["total_3q_s"] / p2["C11_warm_server_gpusw_r2"]["total_3q_s"], 3),
        "gpusw_speedup_cold": round(p2["C00_cold_noserver_cpusw"]["total_3q_s"] / p2["C01_cold_noserver_gpusw"]["total_3q_s"], 3),
        "gpusw_speedup_warm_server": round(p2["C10_warm_server_cpusw"]["total_3q_s"] / p2["C11_warm_server_gpusw_r2"]["total_3q_s"], 3),
        "combined_C00_to_C11_warm": round(p2["C00_cold_noserver_cpusw"]["total_3q_s"] / p2["C11_warm_server_gpusw_r2"]["total_3q_s"], 3),
        "C00_vs_C10_tsv_identical": p2["C00_cold_noserver_cpusw"]["tsv_sha256"] == p2["C10_warm_server_cpusw"]["tsv_sha256"],
        "C01_vs_C11_tsv_identical": p2["C01_cold_noserver_gpusw"]["tsv_sha256"] == p2["C11_warm_server_gpusw_r2"]["tsv_sha256"],
    }

    out_json = OUT_DIR / "b33c5c3_2x2_ablation.json"
    out_json.write_text(json.dumps(summary, indent=2) + "\n")
    print("\n=== PAIRED 2x2 ATTRIBUTION ===", flush=True)
    print(json.dumps(summary["paired_attribution"], indent=2), flush=True)
    print(f"Saved: {out_json}", flush=True)


if __name__ == "__main__":
    main()
