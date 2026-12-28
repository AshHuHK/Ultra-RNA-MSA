"""Next-Gen Fast Engine: Linclust-90 + Riboseek GPU -> cmalign (zero-cmcalibrate) / qcmsearch."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from .config import DatabaseConfig, FastConfig, ToolPaths
from .ss_prior import compute_ss
from .utils import (
    a3m_to_afa_records,
    afa_to_a3m_records,
    norm_acc,
    parse_fasta,
    run_fast_nf,
    write_fasta,
)


def _find_a3m_by_seq(a3m_dir: Path, q_seq: str) -> Tuple[Optional[Path], List[Tuple[str, str]]]:
    q_norm = q_seq.upper().replace("T", "U")
    for p in sorted(a3m_dir.glob("*.a3m")):
        recs = parse_fasta(p)
        if recs:
            s0 = "".join(c for c in recs[0][1] if not c.islower()).replace("-", "").upper().replace("T", "U")
            if s0 == q_norm:
                return p, recs
    return None, []


def _parse_hits_tsv(tsv_path: Path, query_name: str) -> List[Tuple[str, int, int, float]]:
    """Return deduplicated (target_acc, tstart, tend, evalue) preserving best hit per target."""
    out: List[Tuple[str, int, int, float]] = []
    seen = set()
    if not tsv_path.exists():
        return out
    for ln in tsv_path.read_text().splitlines():
        toks = ln.split("\t")
        if len(toks) < 10 or toks[0] != query_name:
            continue
        acc = toks[1].split()[0]
        if acc in seen:
            continue
        seen.add(acc)
        ev = float(toks[4])
        tstart, tend = int(toks[8]), int(toks[9])
        out.append((acc, tstart, tend, ev))
    return out


def _extract_subseqs_sfetch(
    hits: List[Tuple[str, int, int, float]],
    rep_fasta: Path,
    esl_sfetch: str,
    out_fa: Path,
    pad_flank: int = 20,
    crop_to_hit: bool = True,
) -> int:
    """Fast O(K log N) subsequence extraction using esl-sfetch .ssi random-access index."""
    if not hits:
        out_fa.write_text("")
        return 0

    ssi = Path(f"{rep_fasta}.ssi")
    if not ssi.exists():
        subprocess.run([esl_sfetch, "--index", str(rep_fasta)], check=True, stdout=subprocess.DEVNULL)

    keyfile = out_fa.with_suffix(".keys")
    if crop_to_hit:
        # esl-sfetch -Cf expects: <newname> <from> <to> <source_name>
        # Handles reverse complement natively when from > to!
        lines = []
        for idx, (acc, ts, te, _) in enumerate(hits):
            if ts <= te:
                lo = max(1, ts - pad_flank)
                hi = te + pad_flank
                lines.append(f"{acc}/{lo}-{hi} {lo} {hi} {acc}\n")
            else:
                # Reverse strand: esl-sfetch -C reverse-complements when from > to
                hi = ts + pad_flank
                lo = max(1, te - pad_flank)
                lines.append(f"{acc}/{hi}-{lo} {hi} {lo} {acc}\n")
        keyfile.write_text("".join(lines))
        # Note: if hi > seqlen, esl-sfetch -C can error unless we clamp or use full seq.
        # Safely fetch full sequence with -f then crop in Python in O(K) (~0.05s for 10K seqs)!
        full_keys = out_fa.with_suffix(".fkeys")
        full_keys.write_text("".join(f"{acc}\n" for acc, _, _, _ in hits))
        raw_fa = out_fa.with_suffix(".raw.fa")
        with raw_fa.open("w") as fout:
            subprocess.run([esl_sfetch, "-f", str(rep_fasta), str(full_keys)], stdout=fout, check=True)
        full_keys.unlink(missing_ok=True)
        keyfile.unlink(missing_ok=True)

        seq_map = {h.split()[0]: s for h, s in parse_fasta(raw_fa)}
        raw_fa.unlink(missing_ok=True)
        rc_tbl = str.maketrans("ACGTUacgtu", "TGCAAtgcaa")
        written = 0
        with out_fa.open("w") as fout:
            for acc, ts, te, _ in hits:
                s = seq_map.get(acc)
                if not s:
                    continue
                n = len(s)
                if ts <= te:
                    lo = max(1, ts - pad_flank)
                    hi = min(n, te + pad_flank)
                    sub = s[lo - 1 : hi]
                else:
                    lo = max(1, te - pad_flank)
                    hi = min(n, ts + pad_flank)
                    sub = s[lo - 1 : hi].translate(rc_tbl)[::-1]
                if len(sub) >= 10:
                    fout.write(f">{acc}/{lo}-{hi}\n{sub}\n")
                    written += 1
        return written
    else:
        keyfile.write_text("".join(f"{acc}\n" for acc, _, _, _ in hits))
        with out_fa.open("w") as fout:
            subprocess.run([esl_sfetch, "-f", str(rep_fasta), str(keyfile)], stdout=fout, check=True)
        keyfile.unlink(missing_ok=True)
        return len(parse_fasta(out_fa))


def _build_single_seq_cm(
    q_name: str,
    q_seq_rna: str,
    dbn: str,
    cmbuild_bin: str,
    out_cm: Path,
    tmpdir: Path,
) -> None:
    sto_p = tmpdir / "seed.sto"
    rf_str = "x" * len(q_seq_rna)
    sto_p.write_text(
        "# STOCKHOLM 1.0\n"
        f"{q_name:24s} {q_seq_rna}\n"
        f"{'#=GC RF':24s} {rf_str}\n"
        f"{'#=GC SS_cons':24s} {dbn}\n"
        "//\n"
    )
    subprocess.run(
        [cmbuild_bin, "--hand", "-F", str(out_cm), str(sto_p)],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        check=True,
    )


def _parse_cmalign_pfam_to_afa_a3m(
    pfam_sto: Path,
    sfile: Path,
    q_name: str,
    q_seq_rna: str,
    min_bits: float,
) -> Tuple[List[Tuple[str, str]], List[Tuple[str, str]], int]:
    """Parse cmalign --outformat Pfam + --sfile bitscores into query-column AFA and A3M."""
    # Parse sfile bitscores: columns are idx, seq_name, len, cm_from, cm_to, trunc, bit_sc, avg_pp, ...
    scores: Dict[str, float] = {}
    if sfile.exists():
        for ln in sfile.read_text(errors="replace").splitlines():
            s = ln.strip()
            if not s or s.startswith("#"):
                continue
            toks = s.split()
            if len(toks) >= 7:
                try:
                    scores[toks[1]] = float(toks[6])
                except ValueError:
                    pass

    rf_line = ""
    aligned: List[Tuple[str, str]] = []
    for ln in pfam_sto.read_text(errors="replace").splitlines():
        if ln.startswith("#=GC RF"):
            rf_line = ln.split()[-1]
        elif ln.startswith("#") or ln.startswith("//") or not ln.strip():
            continue
        else:
            toks = ln.split()
            if len(toks) >= 2:
                aligned.append((toks[0], toks[1]))

    if not rf_line:
        return [(q_name, q_seq_rna)], [(q_name, q_seq_rna)], 0

    # Match positions are non-gap characters in #=GC RF (consensus columns of single-seq CM == query positions!)
    match_cols = [i for i, c in enumerate(rf_line) if c not in (".", "-", "~")]
    afa_recs: List[Tuple[str, str]] = [(q_name, q_seq_rna)]
    a3m_recs: List[Tuple[str, str]] = [(q_name, q_seq_rna)]
    kept = 0
    seen_seqs = {q_seq_rna}

    for name, aln_str in aligned:
        sc = scores.get(name, 999.0)
        if sc < min_bits:
            continue
        if len(aln_str) != len(rf_line):
            continue
        # AFA: keep only match columns
        afa_chars = []
        a3m_chars = []
        match_set = set(match_cols)
        for idx, ch in enumerate(aln_str):
            if idx in match_set:
                c = "-" if ch in (".", "-", "~") else ch.upper().replace("T", "U")
                afa_chars.append(c)
                a3m_chars.append(c)
            else:
                if ch not in (".", "-", "~"):
                    a3m_chars.append(ch.lower().replace("t", "u"))
        afa_s = "".join(afa_chars)
        a3m_s = "".join(a3m_chars)
        if len(afa_s) != len(q_seq_rna):
            continue
        if a3m_s in seen_seqs:
            continue
        seen_seqs.add(a3m_s)
        afa_recs.append((name, afa_s))
        a3m_recs.append((name, a3m_s))
        kept += 1

    return afa_recs, a3m_recs, kept


def run_fast(
    query_fasta: Path,
    dbs: DatabaseConfig,
    cfg: Optional[FastConfig] = None,
    tools: Optional[ToolPaths] = None,
    output_prefix: Optional[Path] = None,
    tmpdir: Optional[Path] = None,
) -> Dict[str, object]:
    """Run Linclust-90 + Riboseek GPU prefilter + optional zero-cmcalibrate cmalign / qcmsearch."""
    cfg = cfg or FastConfig()
    tools = tools or ToolPaths()
    query_fasta = query_fasta.resolve()

    if not dbs.gpu_target_db:
        raise ValueError("DatabaseConfig.gpu_target_db is required for fast mode")
    if not tools.riboseek_bin or not Path(tools.riboseek_bin).exists():
        raise FileNotFoundError(f"riboseek binary not found: {tools.riboseek_bin}")

    recs = parse_fasta(query_fasta)
    if not recs:
        raise ValueError(f"Empty query FASTA: {query_fasta}")
    q_name = recs[0][0].split()[0]
    q_seq_raw = recs[0][1].upper().replace("-", "")
    q_seq_rna = q_seq_raw.replace("T", "U")
    q_seq_dna = q_seq_raw.replace("U", "T")

    if output_prefix is not None:
        prefix = output_prefix.resolve()
    else:
        prefix = query_fasta.parent / query_fasta.name.split(".")[0]
    prefix.parent.mkdir(parents=True, exist_ok=True)

    owned_tmp = tmpdir is None
    wdir = Path(tempfile.mkdtemp(prefix=f"ultra_rmsa_fast_{os.getpid()}_")) if tmpdir is None else tmpdir.resolve()
    wdir.mkdir(parents=True, exist_ok=True)

    t_total0 = time.monotonic()
    timings: Dict[str, float] = {}

    try:
        # 1. Riboseek GPU search on clustered DB
        q_clean_fa = wdir / "query.fa"
        q_clean_fa.write_text(f">{q_name}\n{q_seq_dna}\n")
        qdb = wdir / "qDB"
        aln = wdir / "aln"
        msa_db = wdir / "msa"
        a3m_dir = wdir / "a3m"
        stmp = wdir / "search_tmp"
        a3m_dir.mkdir(exist_ok=True)
        stmp.mkdir(exist_ok=True)

        env = os.environ.copy()
        env["MMSEQS_FORCE_MERGE"] = "1"
        env.setdefault("CUDA_VISIBLE_DEVICES", "0")

        subprocess.run(
            [tools.riboseek_bin, "createdb", str(q_clean_fa), str(qdb), "--dbtype", "2"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            env=env,
            check=True,
        )

        ts0 = time.monotonic()
        search_cmd = [
            tools.riboseek_bin,
            "search",
            str(qdb),
            dbs.gpu_target_db,
            str(aln),
            str(stmp),
            "-a",
            "1",
            "--max-seqs",
            str(cfg.max_seqs),
            "-e",
            str(cfg.evalue),
            "--threads",
            str(cfg.cpu),
        ]
        if cfg.use_gpu:
            search_cmd += ["--gpu", "1"]
        if cfg.gpu_server:
            search_cmd += ["--gpu-server", "1"]
        subprocess.run(search_cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=env, check=True)
        timings["riboseek_search_s"] = round(time.monotonic() - ts0, 3)

        tm0 = time.monotonic()
        hits_tsv = wdir / "hits.tsv"
        subprocess.run(
            [
                tools.riboseek_bin,
                "convertalis",
                str(qdb),
                dbs.gpu_target_db,
                str(aln),
                str(hits_tsv),
                "--format-output",
                "query,target,fident,alnlen,evalue,bits,qstart,qend,tstart,tend",
                "--threads",
                str(cfg.cpu),
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            env=env,
            check=True,
        )
        hits = _parse_hits_tsv(hits_tsv, q_name)

        # Also unpack direct A3M (fast: ~0.25s) so fallback/none mode has real insertions
        subprocess.run(
            [
                tools.riboseek_bin,
                "result2msa",
                str(qdb),
                dbs.gpu_target_db,
                str(aln),
                str(msa_db),
                "--msa-format-mode",
                "6",
                "--threads",
                str(cfg.cpu),
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            env=env,
            check=True,
        )
        subprocess.run(
            [tools.riboseek_bin, "unpackdb", str(msa_db), str(a3m_dir), "--unpack-suffix", ".a3m", "--unpack-name-mode", "1"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            env=env,
            check=True,
        )
        timings["riboseek_convert_s"] = round(time.monotonic() - tm0, 3)

        out_afa = Path(f"{prefix}.afa")
        out_a3m = Path(f"{prefix}.a3m")
        ss_meta: Dict[str, object] = {}

        if cfg.refine == "none" or not hits or not dbs.rep_fasta:
            _, a3m_recs = _find_a3m_by_seq(a3m_dir, q_seq_rna)
            if not a3m_recs:
                a3m_recs = [(q_name, q_seq_rna)]
            clean_a3m = [(h, s.replace("T", "U").replace("t", "u")) for h, s in a3m_recs]
            afa_recs = a3m_to_afa_records(clean_a3m)
            write_fasta(out_a3m, clean_a3m)
            write_fasta(out_afa, afa_recs)
            refined_n = max(0, len(afa_recs) - 1)

        elif cfg.refine == "cmalign":
            # Cold-start ultra-fast structural refinement: ZERO cmcalibrate!
            # 1) Predict SS (RNAfold or RibonanzaNet2) + build single-seq CM (~0.15s)
            t_ss0 = time.monotonic()
            dbn, ss_meta = compute_ss(
                q_seq_rna,
                tools,
                prior=cfg.ss_prior,
                device=cfg.ss_device,
                shape_method=cfg.shape_method,
            )
            cm_p = wdir / "seed.cm"
            _build_single_seq_cm(q_name, q_seq_rna, dbn, tools.tool("cmbuild"), cm_p, wdir)
            timings["ss_cmbuild_s"] = round(time.monotonic() - t_ss0, 3)

            # 2) Extract cropped candidate subsequences via .ssi index (~0.05-0.3s)
            t_ex0 = time.monotonic()
            cands_fa = wdir / "cands_subseq.fa"
            n_cands = _extract_subseqs_sfetch(
                hits,
                Path(dbs.rep_fasta),
                tools.esl_sfetch_bin,
                cands_fa,
                pad_flank=cfg.pad_flank,
                crop_to_hit=True,
            )
            timings["extract_s"] = round(time.monotonic() - t_ex0, 3)

            # 3) Run cmalign --cpu N --outformat Pfam --sfile scores.txt (NO cmcalibrate needed!)
            t_ca0 = time.monotonic()
            pfam_sto = wdir / "aligned.sto"
            sfile = wdir / "scores.txt"
            if n_cands > 0:
                ca_cmd = [
                    tools.cmalign_bin,
                    "--cpu",
                    str(cfg.cpu),
                    "--outformat",
                    "Pfam",
                    "--sfile",
                    str(sfile),
                    "-o",
                    str(pfam_sto),
                ]
                if len(q_seq_rna) > 250:
                    ca_cmd += ["--cyk", "--tau", "1e-3"]
                ca_cmd += [str(cm_p), str(cands_fa)]
                subprocess.run(
                    ca_cmd,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    check=True,
                )
            timings["cmalign_s"] = round(time.monotonic() - t_ca0, 3)

            if n_cands > 0 and pfam_sto.exists():
                afa_recs, a3m_recs, refined_n = _parse_cmalign_pfam_to_afa_a3m(
                    pfam_sto, sfile, q_name, q_seq_rna, min_bits=cfg.cmalign_min_bits
                )
            else:
                afa_recs, a3m_recs, refined_n = [(q_name, q_seq_rna)], [(q_name, q_seq_rna)], 0
            write_fasta(out_afa, afa_recs)
            write_fasta(out_a3m, a3m_recs)

        elif cfg.refine == "qcmsearch":
            # Full E-value qcmsearch refinement (uses provided calibrated CM or builds+calibrates)
            t_ex0 = time.monotonic()
            cands_fa = wdir / "cands_full.fa"
            n_cands = _extract_subseqs_sfetch(
                hits,
                Path(dbs.rep_fasta),
                tools.esl_sfetch_bin,
                cands_fa,
                pad_flank=cfg.pad_flank,
                crop_to_hit=False,
            )
            timings["extract_s"] = round(time.monotonic() - t_ex0, 3)

            if cfg.cm_path and Path(cfg.cm_path).exists():
                cm_p = Path(cfg.cm_path)
            else:
                t_cm0 = time.monotonic()
                dbn, ss_meta = compute_ss(
                    q_seq_rna, tools, prior=cfg.ss_prior, device=cfg.ss_device, shape_method=cfg.shape_method
                )
                cm_p = wdir / "seed.cm"
                _build_single_seq_cm(q_name, q_seq_rna, dbn, tools.tool("cmbuild"), cm_p, wdir)
                subprocess.run(
                    [tools.tool("cmcalibrate"), "--cpu", str(cfg.cpu), str(cm_p)],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    check=True,
                )
                timings["cmcalibrate_s"] = round(time.monotonic() - t_cm0, 3)

            t_q0 = time.monotonic()
            a2m_p = wdir / "qcm.a2m"
            subprocess.run(
                [tools.tool("qcmsearch"), "--noali", "-A", str(a2m_p), "--cpu", str(cfg.cpu), str(cm_p), str(cands_fa)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=True,
            )
            timings["qcmsearch_s"] = round(time.monotonic() - t_q0, 3)

            hit_recs = parse_fasta(a2m_p) if a2m_p.exists() and a2m_p.stat().st_size > 0 else []
            if not hit_recs:
                afa_recs = [(q_name, q_seq_rna)]
            else:
                tmp_afa = wdir / "qcm.tmp.afa"
                subprocess.run(
                    ["bash", "-c", f"{tools.tool('a3m2msa')} {a2m_p} | grep -ohP '^\\S+' | {tools.tool('fastaNA')} - > {tmp_afa}"],
                    check=True,
                )
                tmp_recs = parse_fasta(tmp_afa)
                lt = len(tmp_recs[0][1]) if tmp_recs else 0
                if lt == len(q_seq_dna):
                    subprocess.run(
                        ["bash", "-c", f"cat {q_clean_fa} {tmp_afa} | {tools.tool('fastaOneLine')} - | {tools.tool('fixAlnX')} - N {out_afa}"],
                        check=True,
                    )
                else:
                    subprocess.run(
                        [
                            "bash",
                            "-c",
                            f"{tools.tool('clustalo')} --p1={q_clean_fa} --p2={tmp_afa} --is-profile --threads={cfg.cpu} "
                            f"| {tools.tool('RemoveNonQueryPosition')} - | {tools.tool('fixAlnX')} - N {out_afa}",
                        ],
                        check=True,
                    )
                afa_recs = [(h, s.upper().replace("T", "U")) for h, s in parse_fasta(out_afa)]
                write_fasta(out_afa, afa_recs)
            a3m_recs = afa_to_a3m_records(afa_recs)
            write_fasta(out_a3m, a3m_recs)
            refined_n = max(0, len(afa_recs) - 1)
        else:
            raise ValueError(f"Unsupported refine mode: {cfg.refine}")

        nf = round(run_fast_nf(tools.tool("fastNf"), out_afa), 3)
        total_s = round(time.monotonic() - t_total0, 3)
        timings["total_s"] = total_s

        return {
            "mode": f"fast:{cfg.refine}:{cfg.sensitivity}",
            "query": str(query_fasta),
            "query_name": q_name,
            "length": len(q_seq_rna),
            "afa_path": str(out_afa),
            "a3m_path": str(out_a3m),
            "riboseek_hits": len(hits),
            "afa_rows": len(parse_fasta(out_afa)),
            "refined_hits": refined_n,
            "fastNf": nf,
            "ss_meta": ss_meta,
            "timings": timings,
            "wall_s": total_s,
        }
    finally:
        if owned_tmp and not cfg.keep_tmpdir:
            shutil.rmtree(wdir, ignore_errors=True)
