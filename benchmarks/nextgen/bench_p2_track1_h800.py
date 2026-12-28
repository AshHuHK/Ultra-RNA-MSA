#!/usr/bin/env python3
"""Phase 2 Track 1 H800 Experimental Suite (Codex §41 compliant):
  Exp A1: Same-resDB post-processing showdown on full 18 GB AF3_c90 (13,174 hits)
          comparing convert_short10, native result2msa+unpackdb, convert_long12,
          fast_resdb2a3m (orig-order vs offset-sorted, all vs dedup), and fastNf,
          with ZERO cross-arm diff inside timed blocks + OS I/O & page-fault telemetry.
  Exp A2: Randomized interleaved end-to-end AF3_c90 system benchmark across
          {single, batch3, batch6} x {server=0,1} x {gpu-sw=0,1} (cold first + warm trials).
  Exp B:  K-1 / K / K+1 (499 / 500 / 501) saturation + exact-tie panel + server_K {250,500,1000}
          vs client_K=500 capacity mismatch on BOTH controlled synthetic DB AND saturated AF3_c90 gt450.
  Exp C:  Family-isolated 15-query DEV-set manifest (with Rfam cmscan annotations) +
          fast_default & fast_loose DNA-fastNf threshold calibration sweep across {2..32}.
"""

from __future__ import annotations

import hashlib
import json
import os
import random
import shutil
import signal
import statistics
import subprocess
import sys
import time
from pathlib import Path

BASE = Path("/inspire/ssd/project/sais-lifescience/public/linzq_hzh/rmsa")
sys.path.insert(0, str(BASE / "ultra-rna-msa"))
from ultra_rmsa.utils import parse_fasta, resolve_relative_strand, revcomp_iupac, sha256_file

RIBO = BASE / "work_agy/riboseek_b33c5c3/build_h800/src/riboseek"
FAST_EXP = BASE / "work_agy/exp_probes/fast_resdb2a3m"
FASTNF = BASE / "work_agy/rmsa-opt/bin/fastNf"
CMSCAN = BASE / "work_agy/rmsa-opt/bin/cmscan"
RFAM_CM = Path("/inspire/ssd/project/sais-lifescience/public/zqlin/rna_central_af3_dataset/rfam/Rfam.cm")
AF3_DIR = BASE / "indexes/full_af3_c90"
AF3_RAW = AF3_DIR / "targetDB"
AF3_SPLIT_GPU = AF3_DIR / "targetDB_split_gpu"
DEV_QDIR = BASE / "p01/panels/pilot_r_dev/queries"
PDB3_DIR = BASE / "work_agy/exp_probes/protenix_consumption_gate/msas"

OUT_DIR = BASE / "work_agy/exp_probes/p2_track1_bench"


def gpu_mem() -> dict:
    ln = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=memory.used,memory.free", "--format=csv,noheader,nounits"],
        text=True,
    ).strip().splitlines()[0]
    u, f = [int(x.strip()) for x in ln.split(",")]
    return {"used_mib": u, "free_mib": f}


def run_cmd(cmd, env=None):
    t0 = time.perf_counter()
    p = subprocess.run([str(x) for x in cmd], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env)
    return p.returncode, time.perf_counter() - t0, p.stdout


def start_gpuserver_ready(db_path: Path, max_seqs: int, ns: str, log_path: Path, max_wait_s: float = 180.0):
    cmd = [str(RIBO), "gpuserver", str(db_path), "--max-seqs", str(max_seqs), "--gpu-server-namespace", ns]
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
    return proc, lf, ready, time.perf_counter() - t0, shm_hash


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
        Path(f"/dev/shm/{shm_hash}").unlink(missing_ok=True)


def run_fastnf_text_value(afa_path: Path) -> tuple[str, float]:
    out = subprocess.check_output([str(FASTNF), str(afa_path)], text=True).strip()
    tok = out.split()[-1] if out else "0"
    return tok, float(tok)


def mean_query_coverage(afa_path: Path) -> float:
    recs = parse_fasta(afa_path)
    if len(recs) <= 1:
        return 0.0
    L = len(recs[0][1])
    if L == 0:
        return 0.0
    covs = [sum(1 for ch in s if ch != "-") / L for _, s in recs[1:]]
    return round(sum(covs) / len(covs), 4)


def fold_unk(s: str) -> str:
    return "".join(ch if ch in "ACGU-acgu" else ("x" if ch.islower() else "X") for ch in s)


def main():
    if OUT_DIR.exists():
        shutil.rmtree(OUT_DIR)
    OUT_DIR.mkdir(parents=True)

    summary = {
        "fastnf_bin_sha256": sha256_file(FASTNF),
        "fast_resdb2a3m_sha256": sha256_file(FAST_EXP),
        "riboseek_sha256": sha256_file(RIBO),
        "exp_a1_same_resdb_exporters": {},
        "exp_a2_interleaved_e2e": {},
        "exp_b_k_saturation": {},
        "exp_c_dev15_calibration": {},
    }

    # Build shared query DBs for single, batch3, batch6
    def make_qdb(tag: str, fa_paths: list[Path]) -> tuple[Path, dict[str, str]]:
        fa_out = OUT_DIR / f"{tag}.fa"
        qmap = {}
        with fa_out.open("w") as f:
            for p in fa_paths:
                recs = parse_fasta(p)
                qname = p.stem
                seq = recs[0][1].upper().replace("U", "T").replace("-", "")
                qmap[qname] = seq
                f.write(f">{qname}\n{seq}\n")
        qdb = OUT_DIR / f"{tag}_db"
        rc, _, out = run_cmd([RIBO, "createdb", fa_out, qdb, "--dbtype", "2"])
        assert rc == 0, out[-500:]
        return qdb, qmap

    q1_db, q1_map = make_qdb("q1_gt450", [DEV_QDIR / "r_gt450_01.fa"])
    q3_db, q3_map = make_qdb("q3_core", [DEV_QDIR / "r_le300_01.fa", DEV_QDIR / "r_b301_450_01.fa", DEV_QDIR / "r_gt450_01.fa"])
    q6_db, q6_map = make_qdb("q6_dev", [
        DEV_QDIR / "r_le300_01.fa", DEV_QDIR / "r_le300_02.fa",
        DEV_QDIR / "r_b301_450_01.fa", DEV_QDIR / "r_b301_450_02.fa",
        DEV_QDIR / "r_gt450_01.fa", DEV_QDIR / "r_gt450_02.fa",
    ])

    # =========================================================================
    # EXP A1: Same-resDB Post-Processing Showdown (3 interleaved rounds, ZERO diff inside timing!)
    # =========================================================================
    print("=== EXP A1: Same-resDB Post-Processing Showdown (full 18 GB AF3_c90, 13,174 hits) ===", flush=True)
    snap_dir = OUT_DIR / "res_snapshot_batch3"
    snap_dir.mkdir()
    snap_res = snap_dir / "resDB"
    env_merge = os.environ.copy()
    env_merge["MMSEQS_FORCE_MERGE"] = "1"
    rc, dt_snap_search, out_s = run_cmd([
        RIBO, "search", q3_db, AF3_RAW, snap_res, snap_dir / "tmp_s",
        "--target-split-db", AF3_SPLIT_GPU,
        "--gpu", "1", "--gpu-sw", "1", "--num-iterations", "1",
        "-e", "1e-3", "--max-seqs", "5000", "--threads", "24",
    ], env=env_merge)
    assert rc == 0, out_s[-800:]
    shutil.rmtree(snap_dir / "tmp_s", ignore_errors=True)
    snap_sha = sha256_file(snap_res)
    print(f"  Saved batch3 resDB snapshot ({snap_res.stat().st_size} B, sha={snap_sha[:12]}, search={dt_snap_search:.2f}s)", flush=True)

    methods = [
        "convert_short10",
        "native_direct_r2m_unpack",
        "convert_long12",
        "fast_exp_all_nosort",
        "fast_exp_all_sorted",
        "fast_exp_dedup_sorted",
    ]
    a1_trials: dict[str, list[dict]] = {m: [] for m in methods}
    rng = random.Random(42)

    for rnd in range(3):
        order = list(methods)
        rng.shuffle(order)
        for m in order:
            w = OUT_DIR / f"a1_r{rnd}_{m}"
            w.mkdir()
            if m == "convert_short10":
                rc, dt, out = run_cmd([
                    RIBO, "convertalis", q3_db, AF3_RAW, snap_res, w / "s10.tsv",
                    "--format-output", "query,target,fident,alnlen,evalue,bits,qstart,qend,tstart,tend",
                    "--threads", "24",
                ])
                assert rc == 0, out[-400:]
                a1_trials[m].append({"round": rnd, "wall_s": round(dt, 4)})
            elif m == "native_direct_r2m_unpack":
                rc1, dt1, out1 = run_cmd([
                    RIBO, "result2msa", q3_db, AF3_RAW, snap_res, w / "msaDB",
                    "--msa-format-mode", "6", "--threads", "24",
                ])
                assert rc1 == 0, out1[-400:]
                rc2, dt2, out2 = run_cmd([
                    RIBO, "unpackdb", w / "msaDB", w / "a3m",
                    "--unpack-suffix", ".a3m", "--unpack-name-mode", "1",
                ])
                assert rc2 == 0, out2[-400:]
                a1_trials[m].append({"round": rnd, "result2msa_s": round(dt1, 4), "unpack_s": round(dt2, 4), "wall_s": round(dt1 + dt2, 4)})
            elif m == "convert_long12":
                rc, dt, out = run_cmd([
                    RIBO, "convertalis", q3_db, AF3_RAW, snap_res, w / "l12.tsv",
                    "--format-output", "query,target,evalue,bits,fident,alnlen,qstart,qend,tstart,tend,qaln,taln",
                    "--threads", "24",
                ])
                assert rc == 0, out[-400:]
                a1_trials[m].append({"round": rnd, "wall_s": round(dt, 4)})
            else:
                mode = "all" if "all" in m else "dedup"
                extra = ["--no-sort-io"] if "nosort" in m else []
                rc, dt, out = run_cmd([
                    FAST_EXP, "export", q3_db, AF3_RAW, snap_res, w,
                    "--mode", mode, "--also-dna-afa", "--threads", "16", *extra,
                ])
                assert rc == 0, out[-500:]
                j = json.loads(out.strip().splitlines()[-1])
                a1_trials[m].append({
                    "round": rnd,
                    "wall_s": round(dt, 4),
                    "cpp_wall_s": j["wall_s"],
                    "logical_slice_mb": j["logical_slice_mb"],
                    "proc_rchar_mb": j["proc_rchar_mb"],
                    "proc_read_bytes_mb": j["proc_read_bytes_mb"],
                    "ru_minflt": j["ru_minflt"],
                    "ru_majflt": j["ru_majflt"],
                })
            # Keep round 0 outputs for offline parity audit; delete rounds 1-2 temp dirs
            if rnd > 0:
                shutil.rmtree(w, ignore_errors=True)

    # Separate untimed parity check on round 0 outputs!
    a1_parity = {}
    r0_dir = OUT_DIR / "a1_r0_native_direct_r2m_unpack/a3m"
    r0_all = OUT_DIR / "a1_r0_fast_exp_all_sorted"
    r0_dedup = OUT_DIR / "a1_r0_fast_exp_dedup_sorted"
    r0_l12 = OUT_DIR / "a1_r0_convert_long12/l12.tsv"

    # Build reference oriented dedup A3M from l12.tsv OUTSIDE timing!
    l12_by_q: dict[str, list[tuple]] = {k: [] for k in q3_map}
    for ln in r0_l12.read_text().splitlines():
        c = ln.split("\t")
        if len(c) >= 12 and c[0] in l12_by_q:
            l12_by_q[c[0]].append((
                float(c[2]), float(c[3]), c[1], int(c[6]), int(c[7]), int(c[8]), int(c[9]), c[10], c[11]
            ))
    for qi, q in enumerate(("r_le300_01", "r_b301_450_01", "r_gt450_01")):
        qseq_dna = q3_map[q]
        L = len(qseq_dna)
        # Check fast_exp_all_sorted vs native direct
        dir_recs = parse_fasta(r0_dir / f"{qi}.a3m")
        all_recs = parse_fasta(r0_all / f"{q}.a3m")
        assert len(dir_recs) == len(all_recs)
        all_fold_match = sum(1 for (_, a), (_, b) in zip(all_recs, dir_recs) if fold_unk(a) == fold_unk(b.replace("T", "U").replace("t", "u")))
        assert all_fold_match == len(all_recs), f"all_sorted vs direct mismatch on {q}"

        # Check fast_exp_dedup_sorted vs oriented l12 (full IUPAC!)
        ref_dedup = [qseq_dna.replace("T", "U")]
        seen = set()
        for ev, bits, tgt, qs, qe, ts, te, qaln, taln in sorted(l12_by_q[q], key=lambda x: (x[0], -x[1], x[2], x[3], x[4], x[5], x[6])):
            if tgt in seen:
                continue
            seen.add(tgt)
            _ = resolve_relative_strand(qs, qe, ts, te)
            if qs > qe:
                qaln = revcomp_iupac(qaln, rna=False)
                taln = revcomp_iupac(taln, rna=False)
                qs, qe = qe, qs
                ts, te = te, ts
            buf = ["-"] * (qs - 1)
            qpos = qs - 1
            for qc, tc in zip(qaln, taln):
                if qc == "-":
                    if tc != "-":
                        buf.append(tc.lower().replace("t", "u"))
                else:
                    buf.append(tc.upper().replace("T", "U"))
                    qpos += 1
            if qpos < L:
                buf.extend(["-"] * (L - qpos))
            ref_dedup.append("".join(buf))
        got_dedup = [s for _, s in parse_fasta(r0_dedup / f"{q}.a3m")]
        assert got_dedup == ref_dedup, f"dedup_sorted vs l12 full-IUPAC mismatch on {q}!"
        # Also time fastNf cleanly on .dna.afa
        t_nf0 = time.perf_counter()
        nf_txt, nf_val = run_fastnf_text_value(r0_dedup / f"{q}.dna.afa")
        dt_nf = time.perf_counter() - t_nf0
        a1_parity[q] = {
            "all_rows_vs_direct_folded_exact": f"{all_fold_match}/{len(all_recs)}",
            "dedup_rows_vs_l12_full_iupac_exact": f"{len(got_dedup)}/{len(ref_dedup)}",
            "dna_fastNf_text": nf_txt,
            "fastNf_s": round(dt_nf, 4),
        }

    # Summarize A1 timings
    a1_summary = {}
    for m, lst in a1_trials.items():
        ws = [x["wall_s"] for x in lst]
        a1_summary[m] = {"raw_trials": lst, "median_s": round(statistics.median(ws), 4), "min_s": min(ws), "max_s": max(ws)}
        print(f"  [A1 {m:26s}] median={a1_summary[m]['median_s']:.4f}s (trials={ws})", flush=True)
    summary["exp_a1_same_resdb_exporters"] = {
        "resdb_snapshot_sha256": snap_sha,
        "methods": a1_summary,
        "parity": a1_parity,
    }
    (OUT_DIR / "p2_track1_h800_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    # Clean round-0 bulky native/l12 outputs after parity verified; keep fast_exp_dedup & resDB snapshot!
    for m in ("convert_short10", "native_direct_r2m_unpack", "convert_long12", "fast_exp_all_nosort", "fast_exp_all_sorted"):
        shutil.rmtree(OUT_DIR / f"a1_r0_{m}", ignore_errors=True)

    # =========================================================================
    # EXP A2: Interleaved End-to-End AF3_c90 Benchmark ({single, batch3, batch6} x {server, sw})
    # =========================================================================
    print("\n=== EXP A2: Interleaved End-to-End AF3_c90 Benchmark (with fast_resdb2a3m) ===", flush=True)
    workloads = [("single_gt450", q1_db, 1), ("batch3_core", q3_db, 3), ("batch6_dev", q6_db, 6)]
    a2_results = {"cold_noserver": {}, "warm_gpuserver": {}}

    # Cold no-server interleaved (sw=0 vs sw=1 across single, batch3, batch6)
    cold_jobs = [(wname, qdb, nq, sw) for (wname, qdb, nq) in workloads for sw in (0, 1)]
    rng.shuffle(cold_jobs)
    for wname, qdb, nq, sw in cold_jobs:
        wd = OUT_DIR / f"a2_cold_{wname}_sw{sw}"
        wd.mkdir()
        res_p = wd / "resDB"
        rc, dt_s, out_s = run_cmd([
            RIBO, "search", qdb, AF3_RAW, res_p, wd / "tmp",
            "--target-split-db", AF3_SPLIT_GPU,
            "--gpu", "1", "--gpu-server", "0", "--gpu-sw", str(sw),
            "--num-iterations", "1", "-e", "1e-3", "--max-seqs", "5000", "--threads", "24",
        ], env=env_merge)
        assert rc == 0, out_s[-600:]
        rc2, dt_e, out_e = run_cmd([
            FAST_EXP, "export", qdb, AF3_RAW, res_p, wd / "exp",
            "--mode", "dedup", "--also-dna-afa", "--threads", "16",
        ])
        assert rc2 == 0, out_e[-400:]
        t_nf0 = time.perf_counter()
        for dna_p in sorted((wd / "exp").glob("*.dna.afa")):
            run_fastnf_text_value(dna_p)
        dt_nf = time.perf_counter() - t_nf0
        tot = dt_s + dt_e + dt_nf
        key = f"{wname}_sw{sw}"
        a2_results["cold_noserver"][key] = {
            "n_queries": nq, "gpu_sw": bool(sw),
            "search_s": round(dt_s, 3), "fast_export_s": round(dt_e, 4), "fastNf_s": round(dt_nf, 4),
            "e2e_s": round(tot, 3), "per_query_s": round(tot / nq, 3),
        }
        print(f"  [A2 cold {key:18s}] search={dt_s:.2f}s exp={dt_e:.3f}s nf={dt_nf:.3f}s -> e2e={tot:.2f}s ({tot/nq:.2f}s/q)", flush=True)
        shutil.rmtree(wd, ignore_errors=True)

    # Warm gpuserver interleaved (3 rounds x {single, batch3, batch6} x {sw=0, sw=1})
    mem0 = gpu_mem()
    ns_a2 = f"p2_a2_{os.getpid()}"
    proc, lf, ready, srv_load_s, shm_h = start_gpuserver_ready(AF3_SPLIT_GPU, 5000, ns_a2, OUT_DIR / "srv_a2.log")
    assert ready, "AF3 gpuserver failed to start"
    mem1 = gpu_mem()
    vram_delta = mem1["used_mib"] - mem0["used_mib"]
    print(f"  AF3 gpuserver ready in {srv_load_s:.2f}s, VRAM delta={vram_delta} MiB (free={mem1['free_mib']} MiB)", flush=True)
    a2_results["warm_gpuserver"]["server_load_s"] = round(srv_load_s, 3)
    a2_results["warm_gpuserver"]["server_vram_delta_mib"] = vram_delta
    a2_results["warm_gpuserver"]["trials"] = {}
    try:
        warm_jobs = [(r, wname, qdb, nq, sw) for r in range(2) for (wname, qdb, nq) in workloads for sw in (0, 1)]
        rng.shuffle(warm_jobs)
        for r, wname, qdb, nq, sw in warm_jobs:
            wd = OUT_DIR / f"a2_warm_r{r}_{wname}_sw{sw}"
            wd.mkdir()
            res_p = wd / "resDB"
            rc, dt_s, out_s = run_cmd([
                RIBO, "search", qdb, AF3_RAW, res_p, wd / "tmp",
                "--target-split-db", AF3_SPLIT_GPU,
                "--gpu", "1", "--gpu-server", "1", "--gpu-server-namespace", ns_a2,
                "--gpu-sw", str(sw),
                "--num-iterations", "1", "-e", "1e-3", "--max-seqs", "5000", "--threads", "24",
            ], env=env_merge)
            assert rc == 0, out_s[-600:]
            rc2, dt_e, out_e = run_cmd([
                FAST_EXP, "export", qdb, AF3_RAW, res_p, wd / "exp",
                "--mode", "dedup", "--also-dna-afa", "--threads", "16",
            ])
            assert rc2 == 0, out_e[-400:]
            t_nf0 = time.perf_counter()
            for dna_p in sorted((wd / "exp").glob("*.dna.afa")):
                run_fastnf_text_value(dna_p)
            dt_nf = time.perf_counter() - t_nf0
            tot = dt_s + dt_e + dt_nf
            key = f"{wname}_sw{sw}"
            a2_results["warm_gpuserver"]["trials"].setdefault(key, []).append({
                "round": r, "n_queries": nq, "gpu_sw": bool(sw),
                "search_s": round(dt_s, 3), "fast_export_s": round(dt_e, 4), "fastNf_s": round(dt_nf, 4),
                "e2e_s": round(tot, 3), "per_query_s": round(tot / nq, 3),
            })
            print(f"  [A2 warm r{r} {key:18s}] search={dt_s:.2f}s exp={dt_e:.3f}s nf={dt_nf:.3f}s -> e2e={tot:.2f}s ({tot/nq:.2f}s/q)", flush=True)
            shutil.rmtree(wd, ignore_errors=True)
    finally:
        stop_gpuserver(proc, lf, shm_h)

    summary["exp_a2_interleaved_e2e"] = a2_results
    (OUT_DIR / "p2_track1_h800_summary.json").write_text(json.dumps(summary, indent=2) + "\n")

    # =========================================================================
    # EXP B: K-1 / K / K+1 (499 / 500 / 501) Saturation + Exact Tie + Server-K Mismatch
    # =========================================================================
    print("\n=== EXP B: K-1/K/K+1 (499/500/501) Saturation, Ties, and Server-K {250, 500, 1000} ===", flush=True)
    b_dir = OUT_DIR / "exp_b_k"
    b_dir.mkdir()
    # B1: Controlled synthetic panel with 505 targets for Q_b301 (exact hits at K=500 boundary!)
    # Create 495 identical full hits (highest tied/near-top), 10 identical shorter hits (exact tie at rank 500!),
    # and 100 unrelated decoys; ALSO test a 499-hit DB, 500-hit DB, and 501-hit DB with client_K=500!
    b301_seq = parse_fasta(DEV_QDIR / "r_b301_450_01.fa")[0][1].upper().replace("U", "T")
    b_qfa = b_dir / "qb.fa"
    b_qfa.write_text(f">q_b301\n{b301_seq}\n")
    b_qdb = b_dir / "qb_db"
    rc, _, _ = run_cmd([RIBO, "createdb", b_qfa, b_qdb, "--dbtype", "2"])
    assert rc == 0

    b1_res = {}
    rng_b = random.Random(123)
    decoy_bases = "ACGT"
    decoys = ["".join(rng_b.choice(decoy_bases) for _ in range(360)) for _ in range(80)]
    for panel_name, n_hi, n_tie in [
        ("K_minus_1_499", 499, 0),
        ("K_exact_500",   500, 0),
        ("K_plus_1_501",  500, 1),   # 500 strong + 1 weaker hit -> rank 501 must be dropped at K=500!
        ("K_tie_495_plus_10", 495, 10),  # 495 strong + 10 exact ties straddling rank 500!
    ]:
        tfa = b_dir / f"{panel_name}.fa"
        with tfa.open("w") as f:
            for i in range(n_hi):
                # Mutate 1 unique position near end or keep high-scoring 350nt match
                s = b301_seq[:340] + "".join(rng_b.choice(decoy_bases) for _ in range(20))
                f.write(f">HI_{i:04d}\n{s}\n")
            tie_core = b301_seq[40:200]  # identical 160-nt exact tie block!
            for j in range(n_tie):
                # Pad with random flanking bases outside alignment window (same tie_core -> exact tied score!)
                f.write(f">TIE_{j:04d}\n{tie_core}\n")
            for k, ds in enumerate(decoys):
                f.write(f">DEC_{k:04d}\n{ds}\n")
        raw_d = b_dir / f"{panel_name}_raw"
        sp_d = b_dir / f"{panel_name}_split"
        gpu_d = b_dir / f"{panel_name}_gpu"
        rc1, _, _ = run_cmd([RIBO, "createdb", tfa, raw_d, "--dbtype", "2"])
        rc_sp, _, _ = run_cmd([
            RIBO, "splitsequence", raw_d, sp_d,
            "--max-seq-len", "10000", "--sequence-overlap", "300",
            "--sequence-split-mode", "1", "--threads", "8",
        ])
        rc2, _, _ = run_cmd([RIBO, "makepaddedseqdb", sp_d, gpu_d, "--threads", "8"])
        assert rc1 == 0 and rc_sp == 0 and rc2 == 0
        rc3, _, _ = run_cmd([FAST_EXP, "build-index", raw_d])
        assert rc3 == 0

        panel_runs = {}
        for sk in (250, 500, 1000):
            ns_b = f"kb_{panel_name}_{sk}_{os.getpid()}"
            proc, lf, ready, _, shm_h = start_gpuserver_ready(gpu_d, sk, ns_b, b_dir / f"srv_{panel_name}_{sk}.log")
            assert ready
            try:
                wd = b_dir / f"run_{panel_name}_sk{sk}"
                wd.mkdir()
                rc_s, _, out_s = run_cmd([
                    RIBO, "search", b_qdb, raw_d, wd / "res", wd / "tmp",
                    "--target-split-db", gpu_d,
                    "--gpu", "1", "--gpu-server", "1", "--gpu-server-namespace", ns_b,
                    "--max-seqs", "500", "-e", "1e-3", "--threads", "8",
                ], env=env_merge)
                assert rc_s == 0, out_s[-500:]
                rc_e, _, out_e = run_cmd([
                    FAST_EXP, "export", b_qdb, raw_d, wd / "res", wd / "exp",
                    "--mode", "dedup", "--threads", "8",
                ])
                assert rc_e == 0, out_e[-400:]
                recs = parse_fasta(wd / "exp/q_b301.a3m")[1:]
                accs = [h.split()[0] for h, _ in recs]
                n_hi_kept = sum(1 for a in accs if a.startswith("HI_"))
                n_tie_kept = sum(1 for a in accs if a.startswith("TIE_"))
                panel_runs[f"server_{sk}_client_500"] = {
                    "returned_total": len(accs),
                    "hi_kept": n_hi_kept,
                    "tie_kept": n_tie_kept,
                    "first5_ties": [a for a in accs if a.startswith("TIE_")][:5],
                }
            finally:
                stop_gpuserver(proc, lf, shm_h)
        b1_res[panel_name] = panel_runs
        print(f"  [Exp B1 {panel_name:18s}] {json.dumps(panel_runs)}", flush=True)

    # B2: Real saturated AF3_c90 query (r_gt450_01) with server_K in {250, 500, 1000} vs client_K = 500!
    b2_res = {}
    b2_sets = {}
    for sk in (250, 500, 1000):
        ns_b2 = f"kb_af3_{sk}_{os.getpid()}"
        proc, lf, ready, load_s, shm_h = start_gpuserver_ready(AF3_SPLIT_GPU, sk, ns_b2, b_dir / f"srv_af3_{sk}.log")
        assert ready
        try:
            wd = b_dir / f"af3_gt450_sk{sk}"
            wd.mkdir()
            rc_s, dt_s, out_s = run_cmd([
                RIBO, "search", q1_db, AF3_RAW, wd / "res", wd / "tmp",
                "--target-split-db", AF3_SPLIT_GPU,
                "--gpu", "1", "--gpu-server", "1", "--gpu-server-namespace", ns_b2,
                "--max-seqs", "500", "-e", "1e-3", "--threads", "24",
            ], env=env_merge)
            assert rc_s == 0, out_s[-600:]
            rc_e, dt_e, out_e = run_cmd([
                FAST_EXP, "export", q1_db, AF3_RAW, wd / "res", wd / "exp",
                "--mode", "dedup", "--also-dna-afa", "--threads", "16",
            ])
            assert rc_e == 0, out_e[-400:]
            recs = parse_fasta(wd / "exp/r_gt450_01.a3m")[1:]
            accs = [h.split()[0] for h, _ in recs]
            b2_sets[sk] = set(accs)
            nf_txt, _ = run_fastnf_text_value(wd / "exp/r_gt450_01.dna.afa")
            b2_res[f"server_{sk}_client_500"] = {
                "server_K": sk, "client_K": 500,
                "unique_targets_returned": len(accs),
                "dna_fastNf_text": nf_txt,
                "search_s": round(dt_s, 3),
                "export_s": round(dt_e, 4),
            }
            shutil.rmtree(wd, ignore_errors=True)
        finally:
            stop_gpuserver(proc, lf, shm_h)
    ref_set = b2_sets[1000]
    for sk in (250, 500, 1000):
        b2_res[f"server_{sk}_client_500"]["overlap_with_sk1000_ref"] = len(b2_sets[sk] & ref_set)
    print(f"  [Exp B2 AF3_c90 gt450 K-mismatch] {json.dumps(b2_res)}", flush=True)
    summary["exp_b_k_saturation"] = {"synthetic_499_500_501_ties": b1_res, "af3_c90_gt450_saturated": b2_res}
    (OUT_DIR / "p2_track1_h800_summary.json").write_text(json.dumps(summary, indent=2) + "\n")

    # =========================================================================
    # EXP C: Family-Isolated 15-Query DEV-Set DNA-fastNf Threshold Calibration
    # =========================================================================
    print("\n=== EXP C: Family-Isolated 15-Query DEV-Set Manifest & DNA-fastNf Calibration ===", flush=True)
    c_dir = OUT_DIR / "exp_c_dev15"
    c_dir.mkdir()
    dev15_paths = sorted(DEV_QDIR.glob("*.fa")) + [PDB3_DIR / "8fcs.fa", PDB3_DIR / "8s95.fa", PDB3_DIR / "7sam.fa"]
    dev15_fa = c_dir / "dev15.fa"
    dev15_meta = {}
    with dev15_fa.open("w") as f:
        for p in dev15_paths:
            qname = p.stem
            seq_rna = parse_fasta(p)[0][1].upper().replace("T", "U").replace("-", "")
            seq_dna = seq_rna.replace("U", "T")
            dev15_meta[qname] = {
                "source_path": str(p),
                "length": len(seq_rna),
                "seq_sha256": hashlib.sha256(seq_rna.encode()).hexdigest(),
                "rfam_hits": [],
            }
            f.write(f">{qname}\n{seq_dna}\n")

    # Annotate exact Rfam families for all 15 DEV queries via cmscan so future held-out >=30 families exclude them!
    tbl_rfam = c_dir / "dev15_rfam.tblout"
    rc_cm, dt_cm, out_cm = run_cmd([CMSCAN, "--cpu", "24", "--noali", "--tblout", tbl_rfam, "-o", "/dev/null", RFAM_CM, dev15_fa])
    assert rc_cm == 0, out_cm[-500:]
    for ln in tbl_rfam.read_text().splitlines():
        if ln.startswith("#") or not ln.strip():
            continue
        toks = ln.split()
        if len(toks) >= 16:
            fam_name, fam_acc, qname, ev = toks[0], toks[1], toks[2], float(toks[15])
            if qname in dev15_meta and ev <= 1e-2:
                dev15_meta[qname]["rfam_hits"].append({"rfam_acc": fam_acc, "rfam_name": fam_name, "evalue": ev})
    for qname, info in dev15_meta.items():
        info["primary_family"] = info["rfam_hits"][0]["rfam_acc"] if info["rfam_hits"] else f"UNANNOTATED_{qname}"

    dev15_db = c_dir / "dev15_db"
    rc, _, _ = run_cmd([RIBO, "createdb", dev15_fa, dev15_db, "--dbtype", "2"])
    assert rc == 0

    # Run BOTH fast_default (-e 1e-3, max-seqs 5000) and fast_loose (-e 10, max-seqs 10000) on full AF3_c90!
    ns_c = f"p2_dev15_{os.getpid()}"
    proc, lf, ready, _, shm_h = start_gpuserver_ready(AF3_SPLIT_GPU, 10000, ns_c, c_dir / "srv_dev15.log")
    assert ready
    arm_stats = {}
    try:
        for arm_name, max_s, eval_s in [("fast_default", "5000", "1e-3"), ("fast_loose", "10000", "10")]:
            ad = c_dir / arm_name
            ad.mkdir()
            rc_s, dt_s, out_s = run_cmd([
                RIBO, "search", dev15_db, AF3_RAW, ad / "res", ad / "tmp",
                "--target-split-db", AF3_SPLIT_GPU,
                "--gpu", "1", "--gpu-server", "1", "--gpu-server-namespace", ns_c,
                "--gpu-sw", "0", "--num-iterations", "1",
                "-e", eval_s, "--max-seqs", max_s, "--threads", "24",
            ], env=env_merge)
            assert rc_s == 0, out_s[-600:]
            rc_e, dt_e, out_e = run_cmd([
                FAST_EXP, "export", dev15_db, AF3_RAW, ad / "res", ad / "exp",
                "--mode", "dedup", "--also-dna-afa", "--threads", "16",
            ])
            assert rc_e == 0, out_e[-400:]
            per_q = {}
            for qname in dev15_meta:
                afa_rna = ad / "exp" / f"{qname}.afa"
                afa_dna = ad / "exp" / f"{qname}.dna.afa"
                rows = len(parse_fasta(afa_rna))
                nf_dna_txt, nf_dna_val = run_fastnf_text_value(afa_dna)
                nf_rna_txt, nf_rna_val = run_fastnf_text_value(afa_rna)
                cov = mean_query_coverage(afa_rna)
                per_q[qname] = {
                    "family": dev15_meta[qname]["primary_family"],
                    "length": dev15_meta[qname]["length"],
                    "afa_rows": rows,
                    "hits": rows - 1,
                    "mean_q_cov": cov,
                    "dna_fastNf_text": nf_dna_txt,
                    "dna_fastNf": nf_dna_val,
                    "rna_legacy_fastNf": nf_rna_val,
                }
            arm_stats[arm_name] = {
                "batch15_search_s": round(dt_s, 3),
                "batch15_export_s": round(dt_e, 4),
                "per_query": per_q,
            }
            print(f"  [Exp C {arm_name}] batch15 search={dt_s:.2f}s export={dt_e:.3f}s", flush=True)
            for qn, st in per_q.items():
                print(f"    {qn:16s} fam={st['family']:18s} L={st['length']:3d} hits={st['hits']:4d} cov={st['mean_q_cov']:.2f} dna_Nf={st['dna_fastNf']:8.3f} (rna_old={st['rna_legacy_fastNf']:7.3f})", flush=True)
            shutil.rmtree(ad / "tmp", ignore_errors=True)
    finally:
        stop_gpuserver(proc, lf, shm_h)

    # Family-grouped routing threshold sweep across candidate DNA-fastNf thresholds
    sweep = {}
    for thr in (2, 4, 8, 12, 16, 20, 24, 32):
        hit_def = sum(1 for q in dev15_meta if arm_stats["fast_default"]["per_query"][q]["dna_fastNf"] >= thr)
        hit_loose = sum(
            1 for q in dev15_meta
            if arm_stats["fast_default"]["per_query"][q]["dna_fastNf"] < thr
            and arm_stats["fast_loose"]["per_query"][q]["dna_fastNf"] >= thr
        )
        fb_strict = len(dev15_meta) - hit_def - hit_loose
        sweep[str(thr)] = {
            "threshold": thr,
            "fast_default_routed": hit_def,
            "fast_loose_routed": hit_loose,
            "strict_fallback_routed": fb_strict,
            "fallback_queries": [
                q for q in dev15_meta
                if arm_stats["fast_default"]["per_query"][q]["dna_fastNf"] < thr
                and arm_stats["fast_loose"]["per_query"][q]["dna_fastNf"] < thr
            ],
        }

    # Freeze exact DEV family exclusion list for Phase 2 held-out >=30 family benchmark!
    dev_excluded_rfam_accs = sorted({
        h["rfam_acc"] for info in dev15_meta.values() for h in info["rfam_hits"]
    })
    (c_dir / "dev15_family_manifest.json").write_text(json.dumps({
        "split": "DEV_ONLY_FROZEN",
        "n_queries": len(dev15_meta),
        "excluded_rfam_accs_for_heldout": dev_excluded_rfam_accs,
        "queries": dev15_meta,
    }, indent=2) + "\n")

    summary["exp_c_dev15_calibration"] = {
        "n_queries": len(dev15_meta),
        "excluded_rfam_accs": dev_excluded_rfam_accs,
        "arms": arm_stats,
        "threshold_sweep": sweep,
    }

    out_sum = OUT_DIR / "p2_track1_h800_summary.json"
    out_sum.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"\nALL PHASE 2 TRACK 1 EXPERIMENTS COMPLETE!\nSaved: {out_sum}", flush=True)


if __name__ == "__main__":
    main()
