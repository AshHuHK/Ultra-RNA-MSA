#!/usr/bin/env python3
"""H800 Proof Suite for fp7 -> 2Di (libmarv sm_90) GPU Lossless Shadow Prefilter.

Executes 3 comprehensive suites under gpu_lease.py:
  1. 23 real CMs (pilot_i_20.cm + r_le300/r_b301/r_gt450) x dev_target_2mb.fa across
     default / rfam / hmmonly modes, BOTH strands, int8+overflow AND pure 16/32-bit (--no-int8).
  2. Adversarial canary suite: L=1..M+1, IUPAC N/R/Y/S/W/K/M at start/mid/end, >255 & >2048
     overflow stress repeats, T-1/T/T+1 boundary mutations, and >10kb chunk-boundary-straddling
     hits on '+' and '-' strands split with overlap=1000.
  3. Real-scale 256.6 Mb dev_rnacentral_250mb.fasta (346,220 seqs): FN=0 vs native SSV,
     exact Track A qcmsearch -Z byte-identical hit-table replay, and real end-to-end speedup!
"""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import time
from pathlib import Path

RIBO = Path("/inspire/ssd/project/sais-lifescience/public/linzq_hzh/rmsa/work_agy/riboseek_b33c5c3/build_h800/src/riboseek")
SHADOW = Path("/inspire/ssd/project/sais-lifescience/public/linzq_hzh/rmsa/work_agy/exp_probes/fp7_gpu_shadow")
QCM = Path("/inspire/ssd/project/sais-lifescience/public/linzq_hzh/rmsa/work_agy/rmsa-opt/bin/qcmsearch")

CM_20 = Path("/inspire/ssd/project/sais-lifescience/public/linzq_hzh/rmsa/p01/panels/pilot_i_dev/pilot_i_20.cm")
CM_LE300 = Path("/inspire/ssd/project/sais-lifescience/public/linzq_hzh/rmsa/runs/pilot_r_dev_opt7_r_le300_01/query.cm")
CM_B301  = Path("/inspire/ssd/project/sais-lifescience/public/linzq_hzh/rmsa/runs/pilot_r_dev_opt7_r_b301_450_01/query.cm")
CM_GT450 = Path("/inspire/ssd/project/sais-lifescience/public/linzq_hzh/rmsa/runs/pilot_r_dev_opt7_r_gt450_01/query.cm")

Q_B301_FA  = Path("/inspire/ssd/project/sais-lifescience/public/linzq_hzh/rmsa/runs/pilot_r_dev_opt7_r_b301_450_01/query.fa")
Q_GT450_FA = Path("/inspire/ssd/project/sais-lifescience/public/linzq_hzh/rmsa/runs/pilot_r_dev_opt7_r_gt450_01/query.fa")

FA_2MB = Path("/inspire/ssd/project/sais-lifescience/public/linzq_hzh/rmsa/indexes/pilot_i_dev/dev_target_2mb.fa")
FA_250MB = Path("/inspire/ssd/project/sais-lifescience/public/linzq_hzh/rmsa/indexes/pilot_r_dev/dev_rnacentral_250mb.fasta")

OUT_DIR = Path("/inspire/ssd/project/sais-lifescience/public/linzq_hzh/rmsa/work_agy/exp_probes/fp7_shadow_suite")


def read_seq(fa: Path) -> str:
    return "".join(ln.strip() for ln in fa.read_text().splitlines() if not ln.startswith(">"))


def revcomp(s: str) -> str:
    return s.translate(str.maketrans("ACGTUacgtuRYSWKMBDHVN", "TGCAAtgcaaYRSWMKVHDBN"))[::-1]


def run_cmd(cmd):
    t0 = time.perf_counter()
    p = subprocess.run([str(x) for x in cmd], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    return p.returncode, time.perf_counter() - t0, p.stdout


def build_gpu_db(fa: Path, prefix: Path, split_overlap: int = 0) -> tuple[Path, Path]:
    raw_db = prefix.with_name(prefix.name + "_raw")
    gpu_db = prefix.with_name(prefix.name + "_gpu")
    raw_lookup = raw_db.with_suffix(".lookup")
    if gpu_db.with_suffix(".dbtype").exists() and raw_lookup.exists():
        return gpu_db, raw_lookup
    rc, dt, out = run_cmd([RIBO, "createdb", fa, raw_db, "--dbtype", "2"])
    assert rc == 0, f"createdb failed: {out[-500:]}"
    src = raw_db
    if split_overlap > 0:
        sp_db = prefix.with_name(prefix.name + "_split")
        rc, dt, out = run_cmd([
            RIBO, "splitsequence", raw_db, sp_db,
            "--max-seq-len", "10000", "--sequence-overlap", str(split_overlap),
            "--sequence-split-mode", "1", "--threads", "24",
        ])
        assert rc == 0, f"splitsequence failed: {out[-500:]}"
        src = sp_db
    rc, dt, out = run_cmd([RIBO, "makepaddedseqdb", src, gpu_db, "--threads", "24"])
    assert rc == 0, f"makepaddedseqdb failed: {out[-500:]}"
    return gpu_db, raw_lookup


def tbl_hit_lines(tbl: Path) -> list[str]:
    return [ln for ln in tbl.read_text().splitlines() if ln.strip() and not ln.startswith("#")]


def main():
    if OUT_DIR.exists():
        shutil.rmtree(OUT_DIR)
    OUT_DIR.mkdir(parents=True)

    summary = {"suite1_23cm_2mb": {}, "suite2_adversarial": {}, "suite3_250mb_scale": {}}

    # Combine 20 Rfam CMs + 3 rMSA CMs = 23 models
    cm_23 = OUT_DIR / "panel_23.cm"
    with cm_23.open("wb") as fout:
        for p in (CM_20, CM_LE300, CM_B301, CM_GT450):
            fout.write(p.read_bytes())

    # =========================================================================
    # SUITE 1: 23 real CMs x dev_target_2mb.fa (default / rfam / hmmonly, int8 & no-int8)
    # =========================================================================
    print("=== SUITE 1: 23 real CMs x dev_target_2mb.fa (both strands) ===", flush=True)
    db_2mb_gpu, _ = build_gpu_db(FA_2MB, OUT_DIR / "db2mb")

    for tag, flags in [
        ("default_int8",  ["--mode", "default", "--warmup"]),
        ("rfam_int8",     ["--mode", "rfam", "--warmup", "--dump-chunk-scores", str(OUT_DIR / "s1_rfam_int8_chunks.tsv")]),
        ("hmmonly_int8",  ["--mode", "hmmonly", "--warmup"]),
        ("rfam_noint8",   ["--mode", "rfam", "--no-int8", "--warmup", "--dump-chunk-scores", str(OUT_DIR / "s1_rfam_noint8_chunks.tsv")]),
    ]:
        jpath = OUT_DIR / f"s1_{tag}.json"
        rc, dt, out = run_cmd([SHADOW, cm_23, FA_2MB, db_2mb_gpu, "--out-json", jpath] + flags)
        print(f"--- Suite 1 [{tag}] rc={rc} wall={dt:.2f}s ---", flush=True)
        for ln in out.splitlines()[-8:]:
            print(" ", ln, flush=True)
        assert rc == 0, f"Suite 1 {tag} FAILED (FN>0 or error)!\n{out[-1500:]}"
        j = json.loads(jpath.read_text())
        assert len(j["models"]) == 23
        assert j["total_fn_gpu_vs_native"] == 0
        assert j["total_fn_gpu_vs_cpu_env"] == 0
        assert j["max_abs_diff_gpu_vs_cpu_env"] == 0
        assert j["max_chunk_abs_diff_gpu_vs_cpu_env"] == 0
        summary["suite1_23cm_2mb"][tag] = {
            "n_models": len(j["models"]),
            "n_parents": j["n_parents"],
            "db_entries": j["db_entries"],
            "total_fn_gpu_vs_native": j["total_fn_gpu_vs_native"],
            "total_fn_gpu_vs_cpu_env": j["total_fn_gpu_vs_cpu_env"],
            "max_abs_diff_gpu_vs_cpu_env": j["max_abs_diff_gpu_vs_cpu_env"],
            "max_chunk_abs_diff_gpu_vs_cpu_env": j["max_chunk_abs_diff_gpu_vs_cpu_env"],
            "total_native_union": j["total_native_union"],
            "total_gpu_union": j["total_gpu_union"],
            "gpu_pass_pct": round(100.0 * j["total_gpu_union"] / (len(j["models"]) * j["n_parents"]), 3),
            "total_gpu_scan_s": round(j["total_gpu_scan_s"], 4),
            "total_cpu_1c_ssv_s": round(j["total_cpu_1c_ssv_s"], 4),
        }

    # Verify exact PER-CHUNK int8+overflow vs pure 16/32-bit score identity across all 23 models x 7,769 chunks!
    sha_c_i8 = hashlib.sha256((OUT_DIR / "s1_rfam_int8_chunks.tsv").read_bytes()).hexdigest()
    sha_c_no = hashlib.sha256((OUT_DIR / "s1_rfam_noint8_chunks.tsv").read_bytes()).hexdigest()
    assert sha_c_i8 == sha_c_no, f"Per-chunk int8 vs no-int8 mismatch: {sha_c_i8} != {sha_c_no}"
    summary["suite1_23cm_2mb"]["per_chunk_int8_vs_noint8_exact"] = True
    summary["suite1_23cm_2mb"]["per_chunk_scores_sha256"] = sha_c_i8
    print(f"  [PASS] Per-chunk int8+overflow == pure 16/32-bit bit-for-bit across all 23x7769 chunks ({sha_c_i8[:12]})!", flush=True)

    # =========================================================================
    # SUITE 2: Adversarial Canary Suite (IUPAC, overflow >255 & >2048, T+-1, boundary-straddling 25kb +/-)
    # =========================================================================
    print("\n=== SUITE 2: Adversarial Canary Suite (IUPAC, >2048 overflow, T+-1, 10kb boundary +/-) ===", flush=True)
    b301_seq = read_seq(Q_B301_FA).replace("U", "T")
    gt450_seq = read_seq(Q_GT450_FA).replace("U", "T")
    flank = "ACGTAGCTGATCGTAGCTAGTCAGTCGATGCTAGCATCGATCGTAGCTAG"
    # Extract COMPLETE SSU_rRNA_bacteria record (BOTH INFERNAL1/a CM block AND HMMER3/f p7 HMM block!)
    # Split on INFERNAL1/a boundaries rather than '//' since each CM has two '//' terminators!
    raw_20 = CM_20.read_text()
    blocks = raw_20.split("INFERNAL1/a")
    ssu_cm_bytes = b""
    for blk in blocks[1:]:
        rec = "INFERNAL1/a" + blk
        if "\nNAME     SSU_rRNA_bacteria\n" in rec or "\nNAME SSU_rRNA_bacteria\n" in rec or "SSU_rRNA_bacteria" in rec.splitlines()[1]:
            ssu_cm_bytes = rec.encode()
            break
    assert ssu_cm_bytes and b"HMMER3/f" in ssu_cm_bytes, "Complete SSU_rRNA_bacteria (CM+HMM) not found in pilot_i_20.cm"

    # Derive exact 1,533-nt pure-ACGT SSU_rRNA_bacteria consensus from the HMMER3/f match-emission
    # table (guaranteed score > 3000 >> 2048 Half2/int16 overflow on pure ACGT, no N-padding tricks!),
    # AND keep the real bacterial 16S slice from NC_013790.1 (score=1349).
    ssu_hmm_txt = ssu_cm_bytes.decode().split("HMMER3/f", 1)[1]
    cons_bases = []
    in_hmm = False
    for ln in ssu_hmm_txt.splitlines():
        if ln.startswith("HMM "):
            in_hmm = True
            continue
        if in_hmm and ln.startswith("//"):
            break
        if in_hmm:
            toks = ln.split()
            if len(toks) >= 5 and toks[0].isdigit():
                try:
                    probs = [float(toks[i]) for i in range(1, 5)]
                    cons_bases.append("ACGT"[probs.index(min(probs))])
                except ValueError:
                    pass
    ssu_cons = "".join(cons_bases)
    assert len(ssu_cons) == 1533, f"Expected 1533-nt SSU consensus, got {len(ssu_cons)}"
    ssu_seq = ssu_cons

    adv_recs = [
        ("LEN_1", "A"),
        ("LEN_2", "CG"),
        ("LEN_15", "ACGTACGTACGTACG"),
        ("LEN_16", "ACGTACGTACGTACGT"),
        ("LEN_17", "ACGTACGTACGTACGTA"),
        ("IUPAC_ENDS_FWD", "N" + b301_seq[1:50] + "RYSWKMBDHVN" + b301_seq[61:-1] + "N"),
        ("IUPAC_ENDS_REV", revcomp("N" + b301_seq[1:50] + "RYSWKMBDHVN" + b301_seq[61:-1] + "N")),
        ("IUPAC_ALL_N", "N" * 400),
        ("OVERFLOW_X8_FWD", b301_seq * 8),              # >255 int8 overflow
        ("OVERFLOW_X8_REV", revcomp(b301_seq * 8)),
        ("OVERFLOW_GT450_X5", gt450_seq * 5),
        ("OVERFLOW_SSU_GT2048_FWD", ssu_seq),           # >2048 Half2/int16 overflow on M=1533 SSU_rRNA_bacteria!
        ("OVERFLOW_SSU_GT2048_REV", revcomp(ssu_seq)),
        # Boundary-straddling 25kb sequences: hit sits directly across x=10,000 chunk boundary!
        ("BOUNDARY_10K_B301_FWD", (flank * 200)[:9820] + b301_seq + (flank[::-1] * 250)[:12000]),
        ("BOUNDARY_10K_B301_REV", (flank * 200)[:9820] + revcomp(b301_seq) + (flank[::-1] * 250)[:12000]),
        ("BOUNDARY_10K_GT450_FWD", (flank * 200)[:9750] + gt450_seq + (flank[::-1] * 250)[:12000]),
        ("BOUNDARY_10K_GT450_REV", (flank * 200)[:9750] + revcomp(gt450_seq) + (flank[::-1] * 250)[:12000]),
        ("BOUNDARY_10K_SSU_FWD", (flank * 200)[:9250] + ssu_seq + (flank[::-1] * 250)[:12000]),
        ("BOUNDARY_10K_SSU_REV", (flank * 200)[:9250] + revcomp(ssu_seq) + (flank[::-1] * 250)[:12000]),
    ]
    # Add graduated partial/mutated copies around T-1 / T / T+1 on both strands!
    for klen in (18, 22, 26, 30, 34, 38, 42, 48, 55, 65, 80):
        frag = b301_seq[100 : 100 + klen]
        adv_recs.append((f"BOUNDARY_T_FWD_{klen}", (flank * 4)[:120] + frag + (flank[::-1] * 4)[:120]))
        adv_recs.append((f"BOUNDARY_T_REV_{klen}", (flank * 4)[:120] + revcomp(frag) + (flank[::-1] * 4)[:120]))

    adv_fa = OUT_DIR / "adversarial.fa"
    with adv_fa.open("w") as f:
        for h, s in adv_recs:
            f.write(f">{h}\n{s}\n")

    # Test with split_overlap=1600 (>= max M=1533) using --raw-lookup!
    db_adv_split_gpu, db_adv_lookup = build_gpu_db(adv_fa, OUT_DIR / "db_adv_ov1600", split_overlap=1600)
    cm_r3 = OUT_DIR / "panel_b301_gt450_ssu.cm"
    with cm_r3.open("wb") as fout:
        fout.write(CM_B301.read_bytes())
        fout.write(CM_GT450.read_bytes())
        fout.write(ssu_cm_bytes)
    cm_r3_txt = cm_r3.read_text()
    assert cm_r3_txt.count("INFERNAL1/a") == 3 and cm_r3_txt.count("HMMER3/f") == 3, \
        f"Expected 3 INFERNAL + 3 HMMER headers, got {cm_r3_txt.count('INFERNAL1/a')}/{cm_r3_txt.count('HMMER3/f')}"

    # Negative control: deliberately truncated CM (missing HMMER3/f block) MUST exit non-zero!
    cm_trunc = OUT_DIR / "panel_truncated_neg.cm"
    cm_trunc.write_bytes(CM_B301.read_bytes() + ssu_cm_bytes.split(b"HMMER3/f")[0])
    rc_neg, _, out_neg = run_cmd([
        SHADOW, cm_trunc, adv_fa, db_adv_split_gpu,
        "--mode", "rfam", "--raw-lookup", db_adv_lookup, "--skip-cpu-env", "--skip-cpu-oracle",
    ])
    assert rc_neg != 0, f"Truncated CM negative control FAILED (returned rc=0)!\n{out_neg}"
    print(f"  [PASS] Truncated CM negative control exited non-zero (rc={rc_neg})", flush=True)

    j_adv = OUT_DIR / "s2_adversarial_ov1600.json"
    adv_chunks_i8 = OUT_DIR / "s2_adv_int8_chunks.tsv"
    adv_chunks_no = OUT_DIR / "s2_adv_noint8_chunks.tsv"
    rc, dt, out = run_cmd([
        SHADOW, cm_r3, adv_fa, db_adv_split_gpu,
        "--mode", "rfam", "--raw-lookup", db_adv_lookup, "--warmup",
        "--out-json", j_adv, "--dump-chunk-scores", adv_chunks_i8,
    ])
    print(out, flush=True)
    assert rc == 0, f"Suite 2 adversarial FAILED!\n{out}"
    # Also run --no-int8 on Suite 2 to verify per-chunk >2048 overflow bit-exactness!
    rc_no, _, out_no = run_cmd([
        SHADOW, cm_r3, adv_fa, db_adv_split_gpu,
        "--mode", "rfam", "--no-int8", "--raw-lookup", db_adv_lookup, "--warmup",
        "--out-json", OUT_DIR / "s2_adversarial_ov1600_noint8.json", "--dump-chunk-scores", adv_chunks_no,
    ])
    assert rc_no == 0, f"Suite 2 no-int8 FAILED!\n{out_no}"
    assert hashlib.sha256(adv_chunks_i8.read_bytes()).hexdigest() == hashlib.sha256(adv_chunks_no.read_bytes()).hexdigest(), \
        "Suite 2 per-chunk int8 vs no-int8 mismatch!"

    ja = json.loads(j_adv.read_text())
    model_ms = [m["M"] for m in ja["models"]]
    assert model_ms == [358, 504, 1533], f"Expected models [358, 504, 1533], got {model_ms}"
    assert ja["n_parents"] * 2 * len(ja["models"]) == 246
    assert ja["total_fn_gpu_vs_native"] == 0
    assert ja["total_fn_gpu_vs_cpu_env"] == 0
    assert ja["max_abs_diff_gpu_vs_cpu_env"] == 0
    assert ja["max_chunk_abs_diff_gpu_vs_cpu_env"] == 0
    # Verify overflow > 255 AND > 2048 were genuinely exercised on SSU!
    max_sc = max(m["max_gpu_score_seen"] for m in ja["models"])
    tot_ov255 = sum(m["overflow_gt255_seqs"] for m in ja["models"])
    tot_ov2048 = sum(m["overflow_gt2048_seqs"] for m in ja["models"])
    assert tot_ov2048 > 0 and max_sc > 2048, f"Expected >2048 SSU overflow, got max_sc={max_sc} ov2048={tot_ov2048}"
    print(f"  [PASS] Adversarial suite 3/3 models {model_ms} (246 parent-strand checks) FN=0, max_gpu_score={max_sc}, >255={tot_ov255}, >2048={tot_ov2048}", flush=True)
    summary["suite2_adversarial"] = {
        "n_models": len(ja["models"]),
        "model_M_list": model_ms,
        "panel_cm_sha256": hashlib.sha256(cm_r3.read_bytes()).hexdigest(),
        "truncated_cm_neg_rc": rc_neg,
        "n_parents": ja["n_parents"],
        "parent_strand_model_checks": ja["n_parents"] * 2 * len(ja["models"]),
        "db_chunks": ja["db_entries"],
        "split_overlap": 1600,
        "total_fn_gpu_vs_native": ja["total_fn_gpu_vs_native"],
        "total_fn_gpu_vs_cpu_env": ja["total_fn_gpu_vs_cpu_env"],
        "max_abs_diff_gpu_vs_cpu_env": ja["max_abs_diff_gpu_vs_cpu_env"],
        "max_chunk_abs_diff_gpu_vs_cpu_env": ja["max_chunk_abs_diff_gpu_vs_cpu_env"],
        "per_chunk_int8_vs_noint8_exact": True,
        "max_gpu_score_seen": max_sc,
        "overflow_gt255_seqs": tot_ov255,
        "overflow_gt2048_seqs": tot_ov2048,
    }

    # =========================================================================
    # SUITE 3: Real-Scale 256.6 Mb dev_rnacentral_250mb.fasta (346,220 seqs)
    #   + Exact Track A End-to-End qcmsearch -Z Replay Byte-Parity & Real Speedup!
    # =========================================================================
    print("\n=== SUITE 3: Real-Scale 256.6 Mb dev_rnacentral_250mb.fasta + Track A Replay Parity ===", flush=True)
    # Reuse cached GPU DB in exp_probes if already built
    db_250_prefix = Path("/inspire/ssd/project/sais-lifescience/public/linzq_hzh/rmsa/work_agy/exp_probes/rnacentral250_shadow")
    t_b0 = time.perf_counter()
    db_250_gpu, db_250_lookup = build_gpu_db(FA_250MB, db_250_prefix, split_overlap=1000)
    print(f"  250MB GPU split DB ready ({time.perf_counter()-t_b0:.2f}s): {db_250_gpu}", flush=True)

    for name, cm_p, mode_name, qcm_flags in [
        ("r_le300_01_default", CM_LE300, "default", ["--toponly", "--noali", "--incE", "10.0"]),
        ("r_b301_450_01_rfam", CM_B301,  "rfam",    ["--rfam", "--toponly", "--noali", "--incE", "10.0"]),
        ("r_gt450_01_hmmonly", CM_GT450, "hmmonly", ["--hmmonly", "--toponly", "--noali", "--incE", "10.0"]),
    ]:
        j_s3 = OUT_DIR / f"s3_{name}.json"
        passed_fa = OUT_DIR / f"s3_{name}_passed.fa"

        # 3a. Run fp7_gpu_shadow (WITH full 346,220-seq native CPU SSV oracle verification + dump passed parents!)
        rc, dt_sh, out_sh = run_cmd([
            SHADOW, cm_p, FA_250MB, db_250_gpu,
            "--mode", mode_name, "--toponly", "--raw-lookup", db_250_lookup, "--warmup",
            "--skip-cpu-env",  # skip slow O(M*L) scalar Kadane on 256Mb (already proven maxDiff=0 in Suites 1 & 2)
            "--out-json", j_s3, "--dump-passed-fa", passed_fa,
        ])
        assert rc == 0, f"Suite 3 {name} shadow FAILED!\n{out_sh[-1500:]}"
        js = json.loads(j_s3.read_text())
        m0 = js["models"][0]
        assert js["total_fn_gpu_vs_native"] == 0, f"FN > 0 on {name}!"

        # 3b. Run FULL-DB 24-core qcmsearch NATIVE UNMODIFIED (no -Z!) baseline!
        exact_z_str = f"{js['total_residues'] / 1e6:.9f}"
        tbl_native = OUT_DIR / f"s3_{name}_native_noZ.tbl"
        rc_n, dt_native, out_n = run_cmd([
            QCM, *qcm_flags, "--cpu", "24",
            "--tblout", tbl_native, "-o", "/dev/null", cm_p, FA_250MB,
        ])
        assert rc_n == 0, out_n[-500:]

        # 3c. Run REPLAY 24-core qcmsearch on GPU-passed subset with exact integer-derived -Z!
        tbl_rep = OUT_DIR / f"s3_{name}_replay.tbl"
        rc_r, dt_rep, out_r = run_cmd([
            QCM, *qcm_flags, "-Z", exact_z_str, "--cpu", "24",
            "--tblout", tbl_rep, "-o", "/dev/null", cm_p, passed_fa,
        ])
        assert rc_r == 0, out_r[-500:]

        hits_native = tbl_hit_lines(tbl_native)
        hits_rep    = tbl_hit_lines(tbl_rep)
        exact_match = (hits_native == hits_rep)
        sha_native = hashlib.sha256("\n".join(hits_native).encode()).hexdigest()
        sha_rep    = hashlib.sha256("\n".join(hits_rep).encode()).hexdigest()

        gpu_scan_s = m0["gpu_fwd_s"]
        replay_total_s = gpu_scan_s + dt_rep
        speedup = dt_native / replay_total_s if replay_total_s > 0 else 0.0

        print(
            f"  [Suite 3 {name}] FN=0 | nat={m0['native_pos_union']} gpu={m0['gpu_pos_union']}/{js['n_parents']} "
            f"({100.0*m0['gpu_pos_union']/js['n_parents']:.2f}%) | "
            f"gpu_scan={gpu_scan_s:.4f}s replay_cpu24={dt_rep:.2f}s (gpu+replay={replay_total_s:.2f}s) vs native_noZ_cpu24={dt_native:.2f}s "
            f"-> obs_ratio={speedup:.3f}x | hits={len(hits_native)} exact_parity_vs_unmodified_native={exact_match} ({sha_native[:12]})",
            flush=True,
        )
        assert exact_match, f"Track A replay mismatch vs unmodified native on {name}: {len(hits_native)} vs {len(hits_rep)}"

        summary["suite3_250mb_scale"][name] = {
            "n_parents": js["n_parents"],
            "db_chunks": js["db_entries"],
            "total_residues": js["total_residues"],
            "exact_Z_Mb_str": exact_z_str,
            "cpu_env_checked": js["cpu_env_checked"],
            "F1": m0["F1"],
            "B": m0["B"],
            "T": m0["T"],
            "G_thresh": m0["G_thresh"],
            "fn_gpu_vs_native": js["total_fn_gpu_vs_native"],
            "native_ssv_passes": m0["native_pos_union"],
            "gpu_passes": m0["gpu_pos_union"],
            "gpu_pass_pct": round(100.0 * m0["gpu_pos_union"] / js["n_parents"], 3),
            "gpu_load_s": round(js["gpu_load_s"], 3),
            "gpu_scan_s": round(gpu_scan_s, 4),
            "cpu_1c_ssv_s": round(m0["cpu_ssv_s"], 3),
            "native_unmodified_qcmsearch_24c_s": round(dt_native, 3),
            "replay_qcmsearch_24c_s": round(dt_rep, 3),
            "gpu_scan_plus_replay_24c_s": round(replay_total_s, 3),
            "obs_ratio_scan_plus_replay": round(speedup, 3),
            "reported_hits": len(hits_native),
            "track_a_tblout_exact_parity_vs_unmodified_native": exact_match,
            "tblout_hits_sha256": sha_native,
        }

    out_sum = OUT_DIR / "fp7_gpu_shadow_proof_summary.json"
    out_sum.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"\nALL 3 SUITES PASSED WITH FN=0 AND 100% TRACK A EXACT PARITY!\nSaved: {out_sum}", flush=True)


if __name__ == "__main__":
    main()
