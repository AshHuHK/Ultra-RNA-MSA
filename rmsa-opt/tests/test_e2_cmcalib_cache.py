#!/usr/bin/env python3
"""Hardened 15-case positive, negative, and adversarial regression suite for cmcalibrate E2 cache."""
import os, re, shutil, subprocess, sys, tempfile, time
from pathlib import Path

BIN = "/inspire/ssd/project/sais-lifescience/public/linzq_hzh/rmsa/work_agy/rmsa-opt/bin/cmcalibrate"
RUN_LE = Path("/inspire/ssd/project/sais-lifescience/public/linzq_hzh/rmsa/runs/pilot_r_dev_opt6_r_le300_01")
RUN_B3 = Path("/inspire/ssd/project/sais-lifescience/public/linzq_hzh/rmsa/runs/pilot_r_dev_opt6_r_b301_450_01")

def strip_ecm(src: Path, dst: Path):
    lines = [l for l in src.read_text().splitlines() if not l.startswith("ECM")]
    dst.write_text("\n".join(lines) + "\n")

def parse_cm(p: Path):
    txt = p.read_text()
    ecms = [l.strip() for l in txt.splitlines() if l.startswith("ECM")]
    non_cm = {}
    for l in txt.splitlines():
        for k in ("NAME", "NSEQ", "EFFN", "CKSUM", "EFP7GF", "MAXL"):
            if l.startswith(k + " "):
                non_cm.setdefault(k, []).append(l.strip())
    # HMM block after first '//'
    parts = txt.split("\n//\n", 1)
    hmm = parts[1] if len(parts) > 1 else ""
    return ecms, non_cm, hmm

def run_cmc(cm_path: Path, args, cache_dir=None, timeout=60):
    env = os.environ.copy()
    if cache_dir is None:
        env.pop("CMCALIB_CACHE_DIR", None)
    else:
        env["CMCALIB_CACHE_DIR"] = str(cache_dir)
    cmd = ["taskset", "-c", "56-79", BIN, "--cpu", "24"] + args + [str(cm_path)]
    t0 = time.monotonic()
    r = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=timeout)
    dt = time.monotonic() - t0
    assert r.returncode == 0, f"cmd failed ({r.returncode}): {cmd}\nSTDERR:\n{r.stderr}\nSTDOUT:\n{r.stdout}"
    return dt, r.stdout, r.stderr

def mutate_one_emission(src: Path, dst: Path):
    lines = src.read_text().splitlines(True)
    in_cm = False
    done = False
    out = []
    for ln in lines:
        if ln.startswith("CM"):
            in_cm = True
        elif in_cm and not done and re.match(r"^\s+(MP|ML|MR)\s+\d+", ln):
            toks = ln.rstrip("\n").split()
            for k in range(len(toks) - 1, 9, -1):
                if toks[k] != "*":
                    old_v = float(toks[k])
                    new_s = f"{old_v + 0.001:.3f}"
                    if new_s == toks[k]:
                        new_s = f"{old_v + 0.002:.3f}"
                    pos = ln.rfind(toks[k])
                    ln = ln[:pos] + new_s + ln[pos + len(toks[k]):]
                    done = True
                    break
        out.append(ln)
    assert done, "Failed to mutate emission"
    dst.write_text("".join(out))

def main():
    tmp = Path(tempfile.mkdtemp(prefix="test_e2_cmcc_"))
    passed = 0
    def ok(msg):
        nonlocal passed
        passed += 1
        print(f"  [PASS {passed:02d}] {msg}", flush=True)

    try:
        # 1. Cold run without env var -> no cache
        cdir = tmp / "cache"
        cm1 = tmp / "le_nocache.cm"
        strip_ecm(RUN_LE / "query.cm", cm1)
        dt1, _, _ = run_cmc(cm1, ["-L", "0.16"], cache_dir=None)
        ref_ecm, ref_noncm, ref_hmm = parse_cm(cm1)
        assert not cdir.exists()
        assert len(ref_ecm) == 4
        ok(f"No env var -> uncached baseline ({dt1:.2f}s, 4 ECMs)")

        # 2. Cold run WITH CMCALIB_CACHE_DIR -> writes 1 x 264B .cmcc
        cm2 = tmp / "le_cold.cm"
        strip_ecm(RUN_LE / "query.cm", cm2)
        dt2, _, _ = run_cmc(cm2, ["-L", "0.16"], cache_dir=cdir)
        files = list(cdir.glob("*.cmcc"))
        assert len(files) == 1 and files[0].stat().st_size == 264, f"bad cache files: {files}"
        ecm2, noncm2, hmm2 = parse_cm(cm2)
        assert ecm2 == ref_ecm and noncm2 == ref_noncm and hmm2 == ref_hmm
        ok(f"Cold cache populate -> 1 file x 264B, exact ECM/HMM ({dt2:.2f}s)")

        # 3. Warm repeat -> fast cache hit, exact ECM & headers
        cm3 = tmp / "le_warm.cm"
        strip_ecm(RUN_LE / "query.cm", cm3)
        dt3, _, _ = run_cmc(cm3, ["-L", "0.16"], cache_dir=cdir)
        ecm3, noncm3, hmm3 = parse_cm(cm3)
        assert dt3 < 0.5, f"expected fast cache hit, got {dt3:.2f}s"
        assert ecm3 == ref_ecm and noncm3 == ref_noncm and hmm3 == ref_hmm
        ok(f"Warm cache hit -> {dt3*1000:.1f} ms, 0-bit identical ECM + headers + fp7")

        # 4. Gray-zone: b301 query.cm -> query.b0.cm (different NSEQ/CKSUM/EFP7GF/fp7 HMM!)
        cdir_b3 = tmp / "cache_b3"
        b3_q = tmp / "b3_q.cm"
        b3_b0_cold = tmp / "b3_b0_cold.cm"
        b3_b0_warm = tmp / "b3_b0_warm.cm"
        strip_ecm(RUN_B3 / "query.cm", b3_q)
        strip_ecm(RUN_B3 / "query.b0.cm", b3_b0_cold)
        strip_ecm(RUN_B3 / "query.b0.cm", b3_b0_warm)
        _, orig_b0_noncm, orig_b0_hmm = parse_cm(b3_b0_warm)
        dt_b0_cold, _, _ = run_cmc(b3_b0_cold, ["-L", "0.16"], cache_dir=None)
        b0_ref_ecm, b0_ref_noncm, b0_ref_hmm = parse_cm(b3_b0_cold)
        dt_q, _, _ = run_cmc(b3_q, ["-L", "0.16"], cache_dir=cdir_b3)
        dt_b0_warm, _, _ = run_cmc(b3_b0_warm, ["-L", "0.16"], cache_dir=cdir_b3)
        b0_warm_ecm, b0_warm_noncm, b0_warm_hmm = parse_cm(b3_b0_warm)
        assert dt_b0_warm < 0.5, f"b0 should hit q cache, got {dt_b0_warm:.2f}s"
        assert b0_warm_ecm == b0_ref_ecm, f"b0 ECM mismatch:\n{b0_warm_ecm}\nvs\n{b0_ref_ecm}"
        assert b0_warm_noncm == b0_ref_noncm and b0_warm_hmm == b0_ref_hmm
        assert b0_warm_noncm["NSEQ"] == ["NSEQ     2", "NSEQ  2"]
        assert b0_warm_noncm["CKSUM"] == ["CKSUM    4178148570", "CKSUM 4178148570"]
        ok(f"Gray-zone b301 q->b0 HIT ({dt_b0_warm*1000:.1f} ms vs {dt_b0_cold:.2f}s cold), exact ECM & b0 own NSEQ/CKSUM/fp7 preserved")

        # 5. Negative: b301 query.b1.cm MUST miss
        b3_b1 = tmp / "b3_b1.cm"
        strip_ecm(RUN_B3 / "query.b1.cm", b3_b1)
        dt_b1, _, _ = run_cmc(b3_b1, ["-L", "0.16"], cache_dir=cdir_b3)
        assert len(list(cdir_b3.glob("*.cmcc"))) == 2
        b1_ecm, _, _ = parse_cm(b3_b1)
        assert b1_ecm != b0_ref_ecm
        ok(f"Negative b301 b1 MISS ({dt_b1:.2f}s), 2 distinct cache entries")

        # 6. Negative: --seed 182 MUST miss
        cm_s182 = tmp / "le_s182.cm"
        strip_ecm(RUN_LE / "query.cm", cm_s182)
        dt_s182, _, _ = run_cmc(cm_s182, ["-L", "0.16", "--seed", "182"], cache_dir=cdir)
        ecm_s182, _, _ = parse_cm(cm_s182)
        assert ecm_s182 != ref_ecm and len(list(cdir.glob("*.cmcc"))) == 2
        ok(f"Negative --seed 182 MISS ({dt_s182:.2f}s), distinct ECMs")

        # 7. Negative: --seed 0 MUST bypass cache (no read, no write)
        n_before = len(list(cdir.glob("*.cmcc")))
        cm_s0 = tmp / "le_s0.cm"
        strip_ecm(RUN_LE / "query.cm", cm_s0)
        dt_s0, _, _ = run_cmc(cm_s0, ["-L", "0.16", "--seed", "0"], cache_dir=cdir)
        assert len(list(cdir.glob("*.cmcc"))) == n_before
        ok(f"Negative --seed 0 BYPASS ({dt_s0:.2f}s), cache count unchanged ({n_before})")

        # 8. Negative: --beta 1e-10 MUST miss
        cm_beta = tmp / "le_beta.cm"
        strip_ecm(RUN_LE / "query.cm", cm_beta)
        dt_beta, _, _ = run_cmc(cm_beta, ["-L", "0.16", "--beta", "1e-10"], cache_dir=cdir)
        assert len(list(cdir.glob("*.cmcc"))) == n_before + 1
        ok(f"Negative --beta 1e-10 MISS ({dt_beta:.2f}s)")

        # 9. Negative: --nonull3 MUST miss
        cm_nn3 = tmp / "le_nn3.cm"
        strip_ecm(RUN_LE / "query.cm", cm_nn3)
        dt_nn3, _, _ = run_cmc(cm_nn3, ["-L", "0.16", "--nonull3"], cache_dir=cdir)
        assert len(list(cdir.glob("*.cmcc"))) == n_before + 2
        ok(f"Negative --nonull3 MISS ({dt_nn3:.2f}s)")

        # 10. Negative: single emission perturbed +0.001 MUST miss
        cm_mut = tmp / "le_mut.cm"
        strip_ecm(RUN_LE / "query.cm", cm_mut)
        mutate_one_emission(cm_mut, cm_mut)
        dt_mut, _, _ = run_cmc(cm_mut, ["-L", "0.16"], cache_dir=cdir)
        assert len(list(cdir.glob("*.cmcc"))) == n_before + 3
        ecm_mut, _, _ = parse_cm(cm_mut)
        assert ecm_mut != ref_ecm
        ok(f"Negative +0.001 single emission mutation MISS ({dt_mut:.2f}s)")

        # 11. Negative: --xfile MUST bypass cache & write tail scores
        cm_xf = tmp / "le_xf.cm"
        strip_ecm(RUN_LE / "query.cm", cm_xf)
        xf = tmp / "tail_scores.x"
        dt_xf, _, _ = run_cmc(cm_xf, ["-L", "0.16", "--xfile", str(xf)], cache_dir=cdir)
        assert xf.exists() and xf.stat().st_size > 100
        ok(f"Negative --xfile BYPASS ({dt_xf:.2f}s), wrote {xf.stat().st_size}B tail scores")

        # 12. Adversarial: corrupted checksum (1-bit flip) -> miss + self-heal
        base_rec = files[0]
        raw = bytearray(base_rec.read_bytes())
        raw[50] ^= 0x01
        base_rec.write_bytes(bytes(raw))
        cm_cor = tmp / "le_corrupt.cm"
        strip_ecm(RUN_LE / "query.cm", cm_cor)
        dt_cor, _, _ = run_cmc(cm_cor, ["-L", "0.16"], cache_dir=cdir)
        assert parse_cm(cm_cor)[0] == ref_ecm
        # verify self-healed (next run hits!)
        cm_heal = tmp / "le_healed.cm"
        strip_ecm(RUN_LE / "query.cm", cm_heal)
        dt_heal, _, _ = run_cmc(cm_heal, ["-L", "0.16"], cache_dir=cdir)
        assert dt_heal < 0.5 and parse_cm(cm_heal)[0] == ref_ecm
        ok(f"Adversarial 1-bit corrupt cache -> rejected ({dt_cor:.2f}s), self-healed ({dt_heal*1000:.1f} ms)")

        # 13. Adversarial: truncated file (100B) -> rejected + exact recompute
        base_rec.write_bytes(base_rec.read_bytes()[:100])
        cm_trunc = tmp / "le_trunc.cm"
        strip_ecm(RUN_LE / "query.cm", cm_trunc)
        dt_trunc, _, _ = run_cmc(cm_trunc, ["-L", "0.16"], cache_dir=cdir)
        assert parse_cm(cm_trunc)[0] == ref_ecm
        ok(f"Adversarial 100B truncated cache -> rejected ({dt_trunc:.2f}s), exact ECM")

        # 14. Adversarial: FIFO at exact <key>.cmcc path -> NO HANG, exact recompute
        fifo_dir = tmp / "cache_fifo"
        fifo_dir.mkdir()
        fifo_path = fifo_dir / base_rec.name
        os.mkfifo(fifo_path)
        cm_fifo = tmp / "le_fifo.cm"
        strip_ecm(RUN_LE / "query.cm", cm_fifo)
        dt_fifo, _, _ = run_cmc(cm_fifo, ["-L", "0.16"], cache_dir=fifo_dir, timeout=20)
        assert parse_cm(cm_fifo)[0] == ref_ecm
        ok(f"Adversarial unopened FIFO at <key>.cmcc -> NO HANG ({dt_fifo:.2f}s), exact ECM")

        # 15. Adversarial: unwritable cache dir (/dev/null/nope) -> fail-soft, exact ECM
        cm_ro = tmp / "le_ro.cm"
        strip_ecm(RUN_LE / "query.cm", cm_ro)
        dt_ro, _, _ = run_cmc(cm_ro, ["-L", "0.16"], cache_dir="/dev/null/nope")
        assert parse_cm(cm_ro)[0] == ref_ecm
        ok(f"Adversarial unwritable cache dir -> fail-soft ({dt_ro:.2f}s), exact ECM")

        print(f"\nALL {passed}/15 E2 CMCALIBRATE CACHE TESTS PASSED!", flush=True)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

if __name__ == "__main__":
    main()
