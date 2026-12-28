"""Adaptive two-tier router: fast GPU probe with automatic strict CM fallback."""

from __future__ import annotations

import time
from dataclasses import replace
from pathlib import Path
from typing import Dict, Optional

from .config import AutoConfig, DatabaseConfig, ToolPaths
from .fast_engine import run_fast
from .strict_engine import run_strict


def run_auto(
    query_fasta: Path,
    dbs: DatabaseConfig,
    cfg: Optional[AutoConfig] = None,
    tools: Optional[ToolPaths] = None,
    output_prefix: Optional[Path] = None,
) -> Dict[str, object]:
    """Run fast Linclust90+Riboseek GPU probe; fall back to strict CM search if fastNf < threshold."""
    cfg = cfg or AutoConfig()
    tools = tools or ToolPaths()
    t0 = time.monotonic()

    # Tier 1: Fast default probe (~5-20s)
    r_fast = run_fast(query_fasta, dbs, cfg=cfg.fast_cfg, tools=tools, output_prefix=output_prefix)
    if float(r_fast["fastNf"]) >= cfg.nf_threshold:
        r_fast["route"] = "FAST_DEFAULT_HIT"
        r_fast["auto_wall_s"] = round(time.monotonic() - t0, 3)
        return r_fast

    # Tier 1b: Optional loose sensitivity probe before full CM fallback
    r_loose = None
    if cfg.retry_loose_before_strict and cfg.fast_cfg.sensitivity != "loose":
        loose_cfg = replace(cfg.fast_cfg, sensitivity="loose", max_seqs=10000, evalue="10")
        r_loose = run_fast(query_fasta, dbs, cfg=loose_cfg, tools=tools, output_prefix=output_prefix)
        if float(r_loose["fastNf"]) >= cfg.nf_threshold:
            r_loose["route"] = "FAST_LOOSE_HIT"
            r_loose["probe_default_nf"] = r_fast["fastNf"]
            r_loose["auto_wall_s"] = round(time.monotonic() - t0, 3)
            return r_loose

    # Tier 2: Automatic fallback to strict full-sensitivity CM engine
    has_strict_dbs = bool(dbs.db1 or dbs.db2)
    if not has_strict_dbs and cfg.fallback_on_empty_strict_db:
        best = r_loose if (r_loose and float(r_loose["fastNf"]) > float(r_fast["fastNf"])) else r_fast
        best["route"] = "FAST_ONLY_NO_STRICT_DB"
        best["auto_wall_s"] = round(time.monotonic() - t0, 3)
        return best

    r_strict = run_strict(query_fasta, dbs, cfg=cfg.strict_cfg, tools=tools, output_prefix=output_prefix)
    r_strict["route"] = "STRICT_CM_FALLBACK"
    r_strict["probe_default_nf"] = r_fast["fastNf"]
    if r_loose is not None:
        r_strict["probe_loose_nf"] = r_loose["fastNf"]
    r_strict["auto_wall_s"] = round(time.monotonic() - t0, 3)
    return r_strict
