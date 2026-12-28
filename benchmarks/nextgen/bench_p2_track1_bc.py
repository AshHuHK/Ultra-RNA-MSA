#!/usr/bin/env python3
"""Continuation of Phase 2 Track 1 H800 Suite: Exp B1/B2 (K-saturation + ties + server-K mismatch)
and Exp C (15-query family-isolated DEV-set Rfam manifest + DNA-fastNf threshold calibration),
merging cleanly into p2_track1_bench/p2_track1_h800_summary.json (preserving verified Exp A1 & A2).
"""

from __future__ import annotations

import hashlib
import json
import os
import random
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

BASE = Path("/inspire/ssd/project/sais-lifescience/public/linzq_hzh/rmsa")
sys.path.insert(0, str(BASE / "ultra-rna-msa"))
from ultra_rmsa.utils import parse_fasta, sha256_file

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


def main():
    sum_path = OUT_DIR / "p2_track1_h800_summary.json"
    summary = json.loads(sum_path.read_text())
    env_merge = os.environ.copy()
    env_merge["MMSEQS_FORCE_MERGE"] = "1"

    # =========================================================================
    # EXP B: K-1 / K / K+1 (499 / 500 / 501) Saturation + Exact Tie + Server-K Mismatch
    # =========================================================================
    print("=== EXP B: K-1/K/K+1 (499/500/501) Saturation, Ties, and Server-K {250, 500, 1000} ===", flush=True)
    b_dir = OUT_DIR / "exp_b_k"
    if b_dir.exists():
        shutil.rmtree(b_dir)
    b_dir.mkdir()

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
    # Add 1 long decoy (>10,000 nt) so MMseqs2 splitsequence does NOT take the no-op symlink
    # shortcut and ALWAYS writes proper `<raw_key>\t<start>+<len>` split headers (preventing
    # makepaddedseqdb length-resort key scrambling under --target-split-db)!
    decoy_11kb = "".join(rng_b.choice(decoy_bases) for _ in range(11000))

    for panel_name, n_hi, n_tie in [
        ("K_minus_1_499", 499, 0),
        ("K_exact_500",   500, 0),
        ("K_plus_1_501",  500, 1),       # 500 strong + 1 weaker hit -> rank 501 dropped at K=500!
        ("K_tie_495_plus_10", 495, 10),  # 495 strong + 10 exact ties straddling rank 500!
    ]:
        tfa = b_dir / f"{panel_name}.fa"
        with tfa.open("w") as f:
            for i in range(n_hi):
                s = b301_seq[:340] + "".join(rng_b.choice(decoy_bases) for _ in range(20))
                f.write(f">HI_{i:04d}\n{s}\n")
            tie_core = b301_seq[40:200]
            for j in range(n_tie):
                f.write(f">TIE_{j:04d}\n{tie_core}\n")
            for k, ds in enumerate(decoys):
                f.write(f">DEC_{k:04d}\n{ds}\n")
            f.write(f">DEC_11KB_SPLIT_SENTINEL\n{decoy_11kb}\n")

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
        # Verify splitsequence ACTUALLY wrote `<int>\t` headers (not a no-op symlink!)
        first_hdr = (sp_d.with_name(sp_d.name + "_h")).read_bytes().split(b"\0", 1)[0].decode().strip()
        assert first_hdr.split("\t")[0].isdigit(), f"splitsequence took no-op symlink shortcut: '{first_hdr}'"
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
                n_dec_kept = sum(1 for a in accs if a.startswith("DEC_"))
                panel_runs[f"server_{sk}_client_500"] = {
                    "returned_total": len(accs),
                    "hi_kept": n_hi_kept,
                    "tie_kept": n_tie_kept,
                    "dec_kept": n_dec_kept,
                    "first5_ties": [a for a in accs if a.startswith("TIE_")][:5],
                }
                assert n_dec_kept == 0, f"Decoy leaked on {panel_name} sk={sk}: {n_dec_kept}"
            finally:
                stop_gpuserver(proc, lf, shm_h)

        # Verify exact K-1 / K / K+1 & tie invariants!
        r500 = panel_runs["server_500_client_500"]
        r1000 = panel_runs["server_1000_client_500"]
        r250 = panel_runs["server_250_client_500"]
        assert r250["returned_total"] == 250 and r250["hi_kept"] == 250
        assert r500["hi_kept"] == n_hi and r1000["hi_kept"] == n_hi
        if panel_name == "K_minus_1_499":
            assert r500["returned_total"] == 499 and r1000["returned_total"] == 499
        elif panel_name == "K_exact_500":
            assert r500["returned_total"] == 500 and r1000["returned_total"] == 500
        elif panel_name == "K_plus_1_501":
            assert r500["returned_total"] == 500 and r500["tie_kept"] == 0
            assert r1000["returned_total"] == 500 and r1000["tie_kept"] == 0
        elif panel_name == "K_tie_495_plus_10":
            assert r500["returned_total"] == 500 and r500["hi_kept"] == 495 and r500["tie_kept"] == 5
            assert r1000["returned_total"] == 500 and r1000["hi_kept"] == 495 and r1000["tie_kept"] == 5

        b1_res[panel_name] = panel_runs
        print(f"  [Exp B1 {panel_name:18s}] PASS -> {json.dumps(panel_runs)}", flush=True)

    # B2: Real saturated AF3_c90 query (r_gt450_01) with server_K in {250, 500, 1000} vs client_K = 500!
    q1_db = OUT_DIR / "q1_gt450_db"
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
    summary["exp_b_k_saturation"] = {
        "upstream_pitfall_note": "MMseqs2 splitsequence takes a no-op symlink shortcut when max(seq_len)<=max_seq_len, causing makepaddedseqdb length-resorting to scramble --target-split-db keys unless split headers (<int>\\t...) are verified!",
        "synthetic_499_500_501_ties": b1_res,
        "af3_c90_gt450_saturated": b2_res,
    }
    sum_path.write_text(json.dumps(summary, indent=2) + "\n")

    # =========================================================================
    # EXP C: Family-Isolated 15-Query DEV-Set DNA-fastNf Threshold Calibration
    # =========================================================================
    print("\n=== EXP C: Family-Isolated 15-Query DEV-Set Manifest & DNA-fastNf Calibration ===", flush=True)
    c_dir = OUT_DIR / "exp_c_dev15"
    if c_dir.exists():
        shutil.rmtree(c_dir)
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
    sum_path.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"\nALL PHASE 2 TRACK 1 EXPERIMENTS (A1+A2+B+C) COMPLETE!\nSaved: {sum_path}", flush=True)


if __name__ == "__main__":
    main()
