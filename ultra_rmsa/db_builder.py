"""Length-guarded Linclust-90 + Riboseek GPU DB + esl-sfetch SSI index builder.

Bypasses O(L^2) pairwise alignment blowups in align2clust on ultra-long (>10 kb)
nucleotide contigs by preserving >max_cluster_len sequences verbatim as singleton
representatives while clustering the <=max_cluster_len pool (99.6%+ of sequences,
including all rRNA/tRNA/riboswitch/Rfam clone families).
"""

from __future__ import annotations

import gzip
import json
import shutil
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Dict, List, Sequence

from .config import ToolPaths


def _open_maybe_gz(path: Path):
    if str(path).endswith(".gz"):
        return gzip.open(path, "rt", errors="replace")
    return path.open("r", buffering=1 << 22, errors="replace")


def build_clustered_gpu_db(
    input_fastas: Sequence[Path],
    output_dir: Path,
    tools: ToolPaths,
    *,
    min_seq_id: float = 0.9,
    coverage: float = 0.8,
    cov_mode: int = 0,
    max_cluster_len: int = 10000,
    threads: int = 24,
    split_memory_limit: str = "64G",
    tmpdir: Path | None = None,
) -> Dict[str, object]:
    """Cluster input FASTA(.gz) files at min_seq_id with length guard and build GPU DB + SSI."""
    if not tools.riboseek_bin or not Path(tools.riboseek_bin).exists():
        raise FileNotFoundError(f"riboseek binary not found: {tools.riboseek_bin}")
    if not tools.esl_sfetch_bin or not Path(tools.esl_sfetch_bin).exists():
        raise FileNotFoundError(f"esl-sfetch binary not found: {tools.esl_sfetch_bin}")

    output_dir = output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    owned_tmp = tmpdir is None
    wdir = Path(tempfile.mkdtemp(prefix="ultra_rmsa_dbbuild_")) if tmpdir is None else tmpdir.resolve()
    wdir.mkdir(parents=True, exist_ok=True)
    lc_tmp = wdir / "lc_tmp"
    lc_tmp.mkdir(exist_ok=True)

    t0 = time.monotonic()
    try:
        le_fa = wdir / "pool_le.fa"
        gt_fa = wdir / "pool_gt.fa"
        n_le = n_gt = b_le = b_gt = 0

        with le_fa.open("w", buffering=1 << 22) as fle, gt_fa.open("w", buffering=1 << 22) as fgt:
            for src in input_fastas:
                hdr: str | None = None
                buf: List[str] = []

                def _flush() -> None:
                    nonlocal n_le, n_gt, b_le, b_gt
                    if hdr is None:
                        return
                    seq = "".join(buf)
                    L = len(seq)
                    if L == 0:
                        return
                    if L <= max_cluster_len:
                        fle.write(hdr)
                        fle.write(seq)
                        fle.write("\n")
                        n_le += 1
                        b_le += L
                    else:
                        fgt.write(hdr)
                        fgt.write(seq)
                        fgt.write("\n")
                        n_gt += 1
                        b_gt += L

                with _open_maybe_gz(Path(src)) as fin:
                    for ln in fin:
                        if ln.startswith(">"):
                            _flush()
                            hdr = ln
                            buf = []
                        else:
                            buf.append(ln.strip())
                _flush()

        t_split = time.monotonic()

        lc_prefix = wdir / "c90"
        subprocess.run(
            [
                tools.riboseek_bin,
                "easy-linclust",
                str(le_fa),
                str(lc_prefix),
                str(lc_tmp),
                "--min-seq-id",
                str(min_seq_id),
                "-c",
                str(coverage),
                "--cov-mode",
                str(cov_mode),
                "--dbtype",
                "2",
                "--threads",
                str(threads),
                "--split-memory-limit",
                split_memory_limit,
                "-v",
                "1",
            ],
            check=True,
        )
        t_lc = time.monotonic()

        rep_fa = output_dir / "clustered_rep.fa"
        clu_tsv = output_dir / "clustered.tsv"
        with rep_fa.open("wb") as fout:
            for part in (Path(f"{lc_prefix}_rep_seq.fasta"), gt_fa):
                if part.exists() and part.stat().st_size > 0:
                    with part.open("rb") as fin:
                        shutil.copyfileobj(fin, fout, length=1 << 22)
        shutil.move(str(Path(f"{lc_prefix}_cluster.tsv")), str(clu_tsv))

        target_db = output_dir / "targetDB"
        target_gpu = output_dir / "targetDB_gpu"
        subprocess.run([tools.riboseek_bin, "createdb", str(rep_fa), str(target_db), "--dbtype", "2", "-v", "1"], check=True)
        t_cdb = time.monotonic()
        subprocess.run([tools.riboseek_bin, "makepaddedseqdb", str(target_db), str(target_gpu), "-v", "1"], check=True)
        t_pad = time.monotonic()
        subprocess.run([tools.esl_sfetch_bin, "--index", str(rep_fa)], check=True)
        t_ssi = time.monotonic()

        rep_n = 0
        with rep_fa.open("rb") as fin:
            for ln in fin:
                if ln.startswith(b">"):
                    rep_n += 1

        raw_n = n_le + n_gt
        meta: Dict[str, object] = {
            "source_fastas": [str(Path(p)) for p in input_fastas],
            "params": {
                "min_seq_id": min_seq_id,
                "coverage": coverage,
                "cov_mode": cov_mode,
                "max_cluster_len": max_cluster_len,
                "threads": threads,
            },
            "raw_seqs": raw_n,
            "clustered_pool_seqs": n_le,
            "bypass_long_seqs": n_gt,
            "rep_seqs": rep_n,
            "rep_bytes": rep_fa.stat().st_size,
            "compression_seq_pct": round(rep_n / max(1, raw_n) * 100, 2),
            "timings_s": {
                "split_s": round(t_split - t0, 2),
                "linclust_s": round(t_lc - t_split, 2),
                "createdb_s": round(t_cdb - t_lc, 2),
                "makepaddedseqdb_s": round(t_pad - t_cdb, 2),
                "ssi_index_s": round(t_ssi - t_pad, 2),
                "total_s": round(t_ssi - t0, 2),
            },
            "paths": {
                "rep_fasta": str(rep_fa),
                "ssi": f"{rep_fa}.ssi",
                "target_db_gpu": str(target_gpu),
                "cluster_tsv": str(clu_tsv),
            },
        }
        (output_dir / "build_meta.json").write_text(json.dumps(meta, indent=2) + "\n")
        return meta
    finally:
        if owned_tmp:
            shutil.rmtree(wdir, ignore_errors=True)
