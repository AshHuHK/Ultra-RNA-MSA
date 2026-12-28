"""Next-Gen Fast Engine: Linclust-90 + Riboseek GPU -> cmalign (zero-cmcalibrate) / qcmsearch."""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union

from .config import DatabaseConfig, FastConfig, ToolPaths
from .ss_prior import compute_ss
from .utils import (
    a3m_to_afa_records,
    afa_to_a3m_records,
    norm_acc,
    parse_fasta,
    resolve_relative_strand,
    revcomp_iupac,
    run_fast_nf_normalized,
    write_fasta,
)


@dataclass(frozen=True)
class HitRecord:
    """Directed Riboseek alignment hit retaining both query and target oriented endpoints."""

    acc: str
    qstart: int
    qend: int
    tstart: int
    tend: int
    evalue: float
    bits: float = 0.0
    fident: float = 0.0
    alnlen: int = 0
    explicit_strand: Optional[str] = None

    @property
    def rel_rev(self) -> bool:
        return resolve_relative_strand(
            self.qstart, self.qend, self.tstart, self.tend, explicit_strand=self.explicit_strand
        )


def _detect_gpuserver_instances(namespace: str = "") -> List[Dict[str, object]]:
    """Inspect local /proc/*/cmdline to find ALL running riboseek gpuserver processes matching namespace."""
    proc_root = Path("/proc")
    if not proc_root.exists():
        return []
    matches: List[Dict[str, object]] = []
    for pid_dir in proc_root.iterdir():
        if not pid_dir.name.isdigit():
            continue
        try:
            raw = (pid_dir / "cmdline").read_bytes()
        except OSError:
            continue
        if not raw or b"gpuserver" not in raw:
            continue
        argv = [tok.decode("utf-8", errors="replace") for tok in raw.split(b"\x00") if tok]
        if "gpuserver" not in argv:
            continue
        g_idx = argv.index("gpuserver")
        db_arg = argv[g_idx + 1] if g_idx + 1 < len(argv) and not argv[g_idx + 1].startswith("-") else ""
        ns_val = ""
        k_val: Optional[int] = None
        for i, tok in enumerate(argv):
            if tok == "--gpu-server-namespace" and i + 1 < len(argv):
                ns_val = argv[i + 1]
            elif tok == "--max-seqs" and i + 1 < len(argv):
                try:
                    k_val = int(argv[i + 1])
                except ValueError:
                    pass
        if ns_val == (namespace or ""):
            cuda_vis = ""
            try:
                env_raw = (pid_dir / "environ").read_bytes()
                for item in env_raw.split(b"\x00"):
                    if item.startswith(b"CUDA_VISIBLE_DEVICES="):
                        cuda_vis = item.decode("utf-8", errors="replace").split("=", 1)[1]
                        break
            except OSError:
                pass
            matches.append({
                "pid": int(pid_dir.name),
                "namespace": ns_val,
                "max_seqs": k_val if k_val is not None else 300,
                "db_arg": db_arg,
                "cuda_visible_devices": cuda_vis,
                "cmdline": argv,
            })
    return matches


def _dedup_native_a3m_records(
    a3m_recs: List[Tuple[str, str]],
) -> List[Tuple[str, str]]:
    """Apply deterministic dedup-by-target-accession matching fast_resdb2a3m --mode dedup exactly.

    Uses full tie-break order: (evalue, -bits, acc, qStart0, qEnd0, tStart0, tEnd0, orig_idx).
    """
    if len(a3m_recs) <= 1:
        return a3m_recs
    q_rec = a3m_recs[0]
    scored: List[Tuple[Tuple[float, float, str, int, int, int, int, int], Tuple[str, str]]] = []
    for idx, (hdr, seq) in enumerate(a3m_recs[1:]):
        toks = hdr.split("\t")
        acc = toks[0].split()[0] if toks else hdr.split()[0]
        bits, ev = 0.0, 1.0
        qs, qe, ts, te = 0, 0, 0, 0
        try:
            # result2msa mode 6 header: acc \t bits \t seqid \t evalue \t qStart0 \t qEnd0 \t qLen \t tStart0 \t tEnd0 \t tLen
            if len(toks) >= 4:
                bits = float(toks[1])
                ev = float(toks[3])
            if len(toks) >= 9:
                qs = int(toks[4])
                qe = int(toks[5])
                ts = int(toks[7])
                te = int(toks[8])
        except ValueError:
            pass
        scored.append(((ev, -bits, acc, qs, qe, ts, te, idx), (hdr, seq)))
    scored.sort(key=lambda item: item[0])
    out = [q_rec]
    seen = set()
    for (_, _, acc, _, _, _, _, _), rec in scored:
        if acc in seen:
            continue
        seen.add(acc)
        out.append(rec)
    return out


def _find_a3m_by_seq(a3m_dir: Path, q_seq: str) -> Tuple[Optional[Path], List[Tuple[str, str]]]:
    q_norm = q_seq.upper().replace("T", "U")
    for p in sorted(a3m_dir.glob("*.a3m")):
        recs = parse_fasta(p)
        if recs:
            s0 = "".join(c for c in recs[0][1] if not c.islower()).replace("-", "").upper().replace("T", "U")
            if s0 == q_norm:
                return p, recs
    return None, []


def _parse_hits_tsv(
    tsv_path: Path,
    query_name: str,
    dedup_target: bool = True,
) -> List[HitRecord]:
    """Parse 10-column Riboseek hits TSV retaining directed (qstart, qend, tstart, tend).

    Expected column order:
      query, target, fident, alnlen, evalue, bits, qstart, qend, tstart, tend [, strand]
    Applies deterministic tie-breaking by (evalue, -bits, acc, qstart, qend, tstart, tend).
    """
    raw: List[HitRecord] = []
    if not tsv_path.exists():
        return raw
    for ln in tsv_path.read_text().splitlines():
        toks = ln.split("\t")
        if len(toks) < 10 or toks[0] != query_name:
            continue
        acc = toks[1].split()[0]
        fident = float(toks[2])
        alnlen = int(toks[3])
        ev = float(toks[4])
        bits = float(toks[5])
        qstart, qend = int(toks[6]), int(toks[7])
        tstart, tend = int(toks[8]), int(toks[9])
        explicit_strand = toks[10].strip() if len(toks) >= 11 and toks[10].strip() in ("+", "-") else None
        raw.append(
            HitRecord(
                acc=acc,
                qstart=qstart,
                qend=qend,
                tstart=tstart,
                tend=tend,
                evalue=ev,
                bits=bits,
                fident=fident,
                alnlen=alnlen,
                explicit_strand=explicit_strand,
            )
        )
    raw.sort(key=lambda r: (r.evalue, -r.bits, r.acc, r.qstart, r.qend, r.tstart, r.tend))
    if not dedup_target:
        return raw
    out: List[HitRecord] = []
    seen = set()
    for r in raw:
        if r.acc in seen:
            continue
        seen.add(r.acc)
        out.append(r)
    return out


def _extract_subseqs_sfetch(
    hits: Sequence[Union[HitRecord, Tuple[str, int, int, float]]],
    rep_fasta: Path,
    esl_sfetch: str,
    out_fa: Path,
    pad_flank: int = 20,
    crop_to_hit: bool = True,
    min_subseq_len: int = 10,
) -> int:
    """Fast O(K log N) subsequence extraction using esl-sfetch .ssi random-access index.

    Uses relative orientation (qstart > qend) XOR (tstart > tend) so hits with reversed query
    coordinates (qstart > qend, tstart < tend) are properly reverse-complemented together with
    both flanks using full IUPAC complementation.
    """
    if not hits:
        out_fa.write_text("")
        return 0

    norm_hits: List[HitRecord] = []
    for h in hits:
        if isinstance(h, HitRecord):
            norm_hits.append(h)
        else:
            acc, ts, te, ev = h
            # Legacy 4-tuple fallback: assumes forward query coordinates (1 < 2)
            norm_hits.append(HitRecord(acc=acc, qstart=1, qend=2, tstart=ts, tend=te, evalue=ev))

    ssi = Path(f"{rep_fasta}.ssi")
    if not ssi.exists():
        subprocess.run([esl_sfetch, "--index", str(rep_fasta)], check=True, stdout=subprocess.DEVNULL)

    # Deduplicate accessions sent to esl-sfetch -f while preserving every interval in norm_hits
    uniq_accs: List[str] = []
    seen_acc = set()
    for r in norm_hits:
        if r.acc not in seen_acc:
            seen_acc.add(r.acc)
            uniq_accs.append(r.acc)

    if crop_to_hit:
        full_keys = out_fa.with_suffix(".fkeys")
        full_keys.write_text("".join(f"{acc}\n" for acc in uniq_accs))
        raw_fa = out_fa.with_suffix(".raw.fa")
        with raw_fa.open("w") as fout:
            subprocess.run([esl_sfetch, "-f", str(rep_fasta), str(full_keys)], stdout=fout, check=True)
        full_keys.unlink(missing_ok=True)

        seq_map = {h.split()[0]: s for h, s in parse_fasta(raw_fa)}
        raw_fa.unlink(missing_ok=True)
        written = 0
        with out_fa.open("w") as fout:
            for idx, r in enumerate(norm_hits):
                s = seq_map.get(r.acc)
                if not s:
                    continue
                n = len(s)
                rel_rev = r.rel_rev  # Raises ValueError on unresolvable single-point hit!
                t_lo = min(r.tstart, r.tend)
                t_hi = max(r.tstart, r.tend)
                lo = max(1, t_lo - pad_flank)
                hi = min(n, t_hi + pad_flank)
                sub = s[lo - 1 : hi]
                if rel_rev:
                    sub = revcomp_iupac(sub, rna=False)
                if len(sub) >= min_subseq_len:
                    strand_ch = "-" if rel_rev else "+"
                    fout.write(
                        f">{r.acc}/{lo}-{hi}:{strand_ch} q={r.qstart}..{r.qend} t={r.tstart}..{r.tend} idx={idx}\n"
                        f"{sub}\n"
                    )
                    written += 1
        return written
    else:
        keyfile = out_fa.with_suffix(".keys")
        keyfile.write_text("".join(f"{acc}\n" for acc in uniq_accs))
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
        if dbs.gpu_target_split_db:
            search_cmd += ["--target-split-db", dbs.gpu_target_split_db]
        gpu_server_prov: Optional[Dict[str, object]] = None
        if cfg.gpu_server:
            if cfg.allow_unverified_gpu_server and cfg.gpu_server_max_seqs is not None:
                server_k = int(cfg.gpu_server_max_seqs)
                gpu_server_prov = {"verified_live": False, "max_seqs": server_k, "namespace": cfg.gpu_server_namespace}
            else:
                insts = _detect_gpuserver_instances(cfg.gpu_server_namespace)
                if len(insts) != 1:
                    raise ValueError(
                        f"gpuserver pre-check failed: expected exactly 1 running gpuserver for "
                        f"namespace={cfg.gpu_server_namespace!r}, found {len(insts)} ({insts}). "
                        "Live gpuserver instance + DB verification is mandatory in production."
                    )
                inst = insts[0]
                expected_db = dbs.gpu_target_split_db or dbs.gpu_target_db
                if not inst["db_arg"] or Path(str(inst["db_arg"])).resolve() != Path(expected_db).resolve():
                    raise ValueError(
                        f"gpuserver DB mismatch: live server serves {inst['db_arg']!r} != requested {expected_db!r}"
                    )
                server_k = int(inst["max_seqs"])
                if cfg.gpu_server_max_seqs is not None and int(cfg.gpu_server_max_seqs) != server_k:
                    raise ValueError(
                        f"gpuserver_max_seqs assertion mismatch: caller passed {cfg.gpu_server_max_seqs} "
                        f"!= live gpuserver --max-seqs={server_k} (pid={inst['pid']})"
                    )
                gpu_server_prov = {"verified_live": True, **inst}
            if server_k < int(cfg.max_seqs):
                raise ValueError(
                    f"gpuserver capacity mismatch: server --max-seqs={server_k} < requested client --max-seqs={cfg.max_seqs} "
                    f"(namespace={cfg.gpu_server_namespace!r}); restart gpuserver with --max-seqs >= {cfg.max_seqs} "
                    "or disable gpu_server to prevent upstream truncation."
                )
            search_cmd += ["--gpu-server", "1"]
            if cfg.gpu_server_namespace:
                search_cmd += ["--gpu-server-namespace", cfg.gpu_server_namespace]
        if cfg.gpu_sw:
            search_cmd += ["--gpu-sw", "1"]
        subprocess.run(search_cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=env, check=True)
        timings["riboseek_search_s"] = round(time.monotonic() - ts0, 3)

        out_afa = Path(f"{prefix}.afa")
        out_a3m = Path(f"{prefix}.a3m")
        ss_meta: Dict[str, object] = {}

        if cfg.export_mode not in ("dedup", "all"):
            raise ValueError(f"Unsupported export_mode: {cfg.export_mode!r} (expected 'dedup' or 'all')")

        # Fast path: when refine == "none" and O(1) binidx + fast_resdb2a3m exist,
        # bypass BOTH convertalis and result2msa completely (~70-80x faster post-processing)!
        use_fast_exp = (
            cfg.refine == "none"
            and cfg.use_fast_exporter
            and bool(tools.fast_resdb2a3m_bin)
            and Path(tools.fast_resdb2a3m_bin).exists()
            and Path(f"{dbs.gpu_target_db}.binidx").exists()
            and Path(f"{dbs.gpu_target_db}_h.binidx").exists()
        )
        if cfg.refine == "none" and cfg.require_fast_exporter and not use_fast_exp:
            raise RuntimeError(
                "require_fast_exporter=True but fast_resdb2a3m binary or targetDB(.binidx/_h.binidx) is missing "
                f"(bin={tools.fast_resdb2a3m_bin}, db={dbs.gpu_target_db})"
            )

        raw_intervals_n = 0
        unique_targets_n = 0
        export_path_tag = "fast_resdb2a3m" if use_fast_exp else "native_result2msa"

        if use_fast_exp:
            tm0 = time.monotonic()
            exp_dir = wdir / "fast_exp"
            exp_dir.mkdir(exist_ok=True)
            exp_proc = subprocess.run(
                [
                    tools.fast_resdb2a3m_bin,
                    "export",
                    str(qdb),
                    dbs.gpu_target_db,
                    str(aln),
                    str(exp_dir),
                    "--mode",
                    cfg.export_mode,
                    "--also-dna-afa",
                    "--threads",
                    str(min(cfg.cpu, 16)),
                ],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                check=True,
            )
            exp_meta = json.loads(exp_proc.stdout)
            if exp_meta.get("schema_version") != 2:
                raise RuntimeError(f"Unsupported fast_resdb2a3m JSON schema_version: {exp_meta.get('schema_version')!r}")
            q_items = exp_meta.get("per_query")
            if not isinstance(q_items, list) or len(q_items) != 1:
                raise RuntimeError(f"fast_resdb2a3m JSON expected exactly 1 per_query item, got {len(q_items) if isinstance(q_items, list) else type(q_items)}")
            q_stat = q_items[0]
            if q_stat.get("qkey") != 0 or q_stat.get("query") != q_name:
                raise RuntimeError(f"fast_resdb2a3m JSON query mismatch: got {q_stat} expected qkey=0 query={q_name!r}")
            for req_key in ("raw_intervals", "unique_targets", "retained_rows"):
                if req_key not in q_stat:
                    raise RuntimeError(f"fast_resdb2a3m JSON missing required field {req_key!r}: {q_stat}")
            raw_intervals_n = int(q_stat["raw_intervals"])
            unique_targets_n = int(q_stat["unique_targets"])
            retained_rows_n = int(q_stat["retained_rows"])

            src_a3m = exp_dir / f"{q_name}.a3m"
            src_afa = exp_dir / f"{q_name}.afa"
            if not src_a3m.is_file() or src_a3m.stat().st_size == 0 or not src_afa.is_file() or src_afa.stat().st_size == 0:
                raise RuntimeError(f"fast_resdb2a3m produced missing or empty outputs for {q_name}")
            actual_afa_nonq = len(parse_fasta(src_afa)) - 1
            if actual_afa_nonq != retained_rows_n:
                raise RuntimeError(
                    f"fast_resdb2a3m row-count mismatch for {q_name}: JSON retained_rows={retained_rows_n} != afa non-query rows={actual_afa_nonq}"
                )
            shutil.copy2(src_a3m, out_a3m)
            shutil.copy2(src_afa, out_afa)
            timings["fast_export_s"] = round(time.monotonic() - tm0, 3)
            hits = []
            refined_n = retained_rows_n
        else:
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
            raw_hits_all = _parse_hits_tsv(hits_tsv, q_name, dedup_target=False)
            raw_intervals_n = len(raw_hits_all)
            hits = _parse_hits_tsv(hits_tsv, q_name, dedup_target=True)
            unique_targets_n = len(hits)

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

        if use_fast_exp:
            pass
        elif cfg.refine == "none" or not hits or not dbs.rep_fasta:
            _, a3m_recs = _find_a3m_by_seq(a3m_dir, q_seq_rna)
            if not a3m_recs:
                a3m_recs = [(q_name, q_seq_rna)]
            clean_a3m = [(h, s.replace("T", "U").replace("t", "u")) for h, s in a3m_recs]
            if cfg.export_mode == "dedup":
                clean_a3m = _dedup_native_a3m_records(clean_a3m)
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

        # Track B Nf scoring: score DNA-normalized temporary copy (U->T, non-ACGT->N) so RNA U
        # does not collide with gap code 0 in fastNf, while keeping out_afa/out_a3m untouched as RNA!
        nf_dna_raw, nf_legacy_raw, nf_meta = run_fast_nf_normalized(tools.tool("fastNf"), out_afa)
        total_s = round(time.monotonic() - t_total0, 3)
        timings["total_s"] = total_s

        return {
            "mode": f"fast:{cfg.refine}:{cfg.sensitivity}",
            "query": str(query_fasta),
            "query_name": q_name,
            "length": len(q_seq_rna),
            "afa_path": str(out_afa),
            "a3m_path": str(out_a3m),
            "export_path": export_path_tag,
            "export_mode": cfg.export_mode,
            "riboseek_hits": unique_targets_n if cfg.export_mode == "dedup" else raw_intervals_n,
            "riboseek_raw_intervals": raw_intervals_n,
            "riboseek_unique_targets": unique_targets_n,
            "riboseek_retained_rows": refined_n,
            "afa_rows": len(parse_fasta(out_afa)),
            "refined_hits": refined_n,
            "fastNf": nf_dna_raw,
            "fastNf_raw": nf_dna_raw,
            "fastNf_legacy_raw": nf_legacy_raw,
            "fastNf_norm_version": nf_meta["norm_version"],
            "fastNf_bin_sha256": nf_meta["fastnf_bin_sha256"],
            "ss_meta": ss_meta,
            "timings": timings,
            "gpu_server_provenance": gpu_server_prov,
            "search_cmd": search_cmd,
            "wall_s": total_s,
        }
    finally:
        if owned_tmp and not cfg.keep_tmpdir:
            shutil.rmtree(wdir, ignore_errors=True)
