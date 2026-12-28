"""Unified CLI for Ultra-RNA-MSA (replaces legacy rMSA.pl)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .auto_engine import run_auto
from .config import AutoConfig, DatabaseConfig, FastConfig, StrictConfig, ToolPaths
from .db_builder import build_clustered_gpu_db
from .fast_engine import run_fast
from .ss_prior import compute_ss
from .strict_engine import run_strict
from .utils import parse_fasta, run_fast_nf


def _split_colon(val: str):
    return [x for x in val.split(":") if x] if val else []


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="ultra-rmsa", description="Ultra-RNA-MSA unified RNA MSA orchestrator")
    sub = p.add_subparsers(dest="cmd", required=True)

    # run subcommand
    pr = sub.add_parser("run", help="Run RNA MSA search in strict, fast, or auto mode")
    pr.add_argument("query", type=Path, help="Single-sequence query FASTA")
    pr.add_argument("--mode", choices=("strict", "fast", "auto"), default="auto")
    pr.add_argument("-o", "--output-prefix", type=Path, default=None, help="Output file prefix (default: <query_dir>/<stem>)")
    pr.add_argument("--cpu", type=int, default=24)
    pr.add_argument("--tmpdir", type=Path, default=None)
    pr.add_argument("--keep-tmpdir", action="store_true")

    # Strict mode DBs
    pr.add_argument("--db0", default="", help="Rfam.cm path")
    pr.add_argument("--db1", default="", help="Colon-separated Watson-strand BLAST DBs (e.g. RNAcentral)")
    pr.add_argument("--db2", default="", help="Colon-separated both-strand BLAST DBs (e.g. nt)")
    pr.add_argument("--db0to1", default="", help="Rfam-to-db1 annotation TSV(.gz)")
    pr.add_argument("--db0to2", default="", help="Rfam-to-db2 full_region(.gz)")
    pr.add_argument("--fast-level", type=int, default=1, choices=(0, 1, 2), help="rMSA strict heuristic level")
    pr.add_argument("--ssfile", default="", help="Optional external dot-bracket SS file")

    # Fast mode DBs & options
    pr.add_argument("--gpu-db", default="", help="Clustered Riboseek targetDB_gpu path")
    pr.add_argument("--rep-fasta", default="", help="Representative FASTA matching --gpu-db (with .ssi index)")
    pr.add_argument("--no-gpu", action="store_true", help="Disable CUDA in Riboseek search")
    pr.add_argument("--gpu-server", action="store_true", help="Connect to persistent riboseek --gpu-server daemon")
    pr.add_argument("--sensitivity", choices=("default", "loose"), default="default")
    pr.add_argument("--max-seqs", type=int, default=0, help="Override Riboseek --max-seqs")
    pr.add_argument("--evalue", default="", help="Override Riboseek -e")
    pr.add_argument("--refine", choices=("none", "cmalign", "qcmsearch"), default="none")
    pr.add_argument("--cm", default="", help="Optional pre-calibrated CM for --refine qcmsearch")
    pr.add_argument("--cmalign-min-bits", type=float, default=15.0)
    pr.add_argument("--nf-threshold", type=float, default=16.0, help="Auto mode fastNf saturation threshold")
    pr.add_argument("--no-retry-loose", action="store_true", help="In auto mode, fall back directly from default to strict")

    # Secondary structure prior
    pr.add_argument("--ss-prior", choices=("rnafold", "ribonanza"), default="rnafold")
    pr.add_argument("--ss-device", default="cpu", help="Device for RibonanzaNet2 (cpu or cuda)")
    pr.add_argument("--metrics-json", type=Path, default=None, help="Optional path to dump run metrics JSON")

    # ss subcommand
    ps = sub.add_parser("ss", help="Predict RNA secondary structure via RNAfold or RibonanzaNet2+SHAPE")
    ps.add_argument("query", type=Path)
    ps.add_argument("--prior", choices=("rnafold", "ribonanza"), default="ribonanza")
    ps.add_argument("--device", default="cpu")

    # nf subcommand
    pn = sub.add_parser("nf", help="Compute fastNf for an AFA alignment")
    pn.add_argument("afa", type=Path)

    # build-db subcommand
    pb = sub.add_parser("build-db", help="Build length-guarded Linclust-90 + Riboseek GPU DB + SSI index")
    pb.add_argument("inputs", nargs="+", type=Path, help="Input FASTA or FASTA.gz sequence files")
    pb.add_argument("-o", "--output-dir", type=Path, required=True)
    pb.add_argument("--min-seq-id", type=float, default=0.9)
    pb.add_argument("-c", "--coverage", type=float, default=0.8)
    pb.add_argument("--cov-mode", type=int, default=0)
    pb.add_argument("--max-cluster-len", type=int, default=10000, help="Bypass align2clust on contigs longer than this (nt)")
    pb.add_argument("--threads", type=int, default=24)
    pb.add_argument("--split-memory-limit", default="64G")

    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    tools = ToolPaths()

    if args.cmd == "nf":
        val = run_fast_nf(tools.tool("fastNf"), args.afa)
        print(f"{val:.4f}")
        return 0

    if args.cmd == "build-db":
        meta = build_clustered_gpu_db(
            args.inputs,
            args.output_dir,
            tools,
            min_seq_id=args.min_seq_id,
            coverage=args.coverage,
            cov_mode=args.cov_mode,
            max_cluster_len=args.max_cluster_len,
            threads=args.threads,
            split_memory_limit=args.split_memory_limit,
        )
        print(json.dumps(meta, indent=2))
        return 0

    if args.cmd == "ss":
        recs = parse_fasta(args.query)
        seq = recs[0][1].upper().replace("T", "U")
        dbn, meta = compute_ss(seq, tools, prior=args.prior, device=args.device)
        print(dbn)
        print(json.dumps(meta, indent=2), file=sys.stderr)
        return 0

    dbs = DatabaseConfig(
        db0=args.db0,
        db1=_split_colon(args.db1),
        db2=_split_colon(args.db2),
        db0to1=args.db0to1,
        db0to2=args.db0to2,
        gpu_target_db=args.gpu_db,
        rep_fasta=args.rep_fasta,
    )
    strict_cfg = StrictConfig(
        cpu=args.cpu,
        fast=args.fast_level,
        ssfile=args.ssfile,
        ss_prior=args.ss_prior,
        ss_device=args.ss_device,
        keep_tmpdir=args.keep_tmpdir,
    )
    fast_cfg = FastConfig(
        cpu=args.cpu,
        use_gpu=not args.no_gpu,
        gpu_server=args.gpu_server,
        sensitivity=args.sensitivity,
        max_seqs=args.max_seqs if args.max_seqs > 0 else (10000 if args.sensitivity == "loose" else 5000),
        evalue=args.evalue if args.evalue else ("10" if args.sensitivity == "loose" else "1e-3"),
        refine=args.refine,
        cm_path=args.cm,
        cmalign_min_bits=args.cmalign_min_bits,
        ss_prior=args.ss_prior,
        ss_device=args.ss_device,
        keep_tmpdir=args.keep_tmpdir,
    )

    if args.mode == "strict":
        res = run_strict(args.query, dbs, cfg=strict_cfg, tools=tools, output_prefix=args.output_prefix, tmpdir=args.tmpdir)
    elif args.mode == "fast":
        res = run_fast(args.query, dbs, cfg=fast_cfg, tools=tools, output_prefix=args.output_prefix, tmpdir=args.tmpdir)
    else:
        auto_cfg = AutoConfig(
            nf_threshold=args.nf_threshold,
            fast_cfg=fast_cfg,
            strict_cfg=strict_cfg,
            retry_loose_before_strict=not args.no_retry_loose,
        )
        res = run_auto(args.query, dbs, cfg=auto_cfg, tools=tools, output_prefix=args.output_prefix)

    txt = json.dumps(res, indent=2)
    print(txt)
    if args.metrics_json is not None:
        args.metrics_json.parent.mkdir(parents=True, exist_ok=True)
        args.metrics_json.write_text(txt + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
