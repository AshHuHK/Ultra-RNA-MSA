"""Adaptive two-tier router: fast GPU probe with automatic strict CM fallback."""

from __future__ import annotations

import shutil
import tempfile
import time
from dataclasses import replace
from pathlib import Path
from typing import Dict, Optional

from .config import AutoConfig, DatabaseConfig, ToolPaths
from .fast_engine import run_fast
from .strict_engine import run_strict


def _publish_arm_outputs(arm_prefix: Path, final_prefix: Path, res: Dict[str, object]) -> Dict[str, object]:
    """Copy winning arm's artifacts from its private staging directory to final_prefix."""
    final_prefix.parent.mkdir(parents=True, exist_ok=True)
    arm_dir = arm_prefix.parent
    arm_stem = arm_prefix.name
    for src in sorted(arm_dir.iterdir()):
        if src.is_file() and src.name.startswith(arm_stem):
            suffix = src.name[len(arm_stem) :]
            shutil.copy2(src, Path(f"{final_prefix}{suffix}"))
    out = dict(res)
    for key in ("afa_path", "a3m_path", "cm_path", "dbn_path"):
        val = out.get(key)
        if isinstance(val, str) and val.startswith(str(arm_prefix)):
            out[key] = f"{final_prefix}{val[len(str(arm_prefix)):]}"
    return out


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
    query_fasta = Path(query_fasta).resolve()
    final_prefix = (
        Path(output_prefix).resolve()
        if output_prefix is not None
        else query_fasta.with_suffix("")
    )
    t0 = time.monotonic()

    staging_root = Path(tempfile.mkdtemp(prefix=f".{final_prefix.name}_auto_", dir=str(final_prefix.parent)))
    try:
        # Tier 1: Fast default probe (~5-20s) in its own isolated directory
        fast_dir = staging_root / "fast_default"
        fast_dir.mkdir()
        fast_prefix = fast_dir / final_prefix.name
        r_fast = run_fast(query_fasta, dbs, cfg=cfg.fast_cfg, tools=tools, output_prefix=fast_prefix)
        if float(r_fast["fastNf"]) >= cfg.nf_threshold:
            out = _publish_arm_outputs(fast_prefix, final_prefix, r_fast)
            out["route"] = "FAST_DEFAULT_HIT"
            out["auto_wall_s"] = round(time.monotonic() - t0, 3)
            return out

        # Tier 1b: Optional loose sensitivity probe in its own isolated directory
        r_loose = None
        loose_prefix = None
        if cfg.retry_loose_before_strict and cfg.fast_cfg.sensitivity != "loose":
            loose_dir = staging_root / "fast_loose"
            loose_dir.mkdir()
            loose_prefix = loose_dir / final_prefix.name
            loose_cfg = replace(cfg.fast_cfg, sensitivity="loose", max_seqs=10000, evalue="10")
            r_loose = run_fast(query_fasta, dbs, cfg=loose_cfg, tools=tools, output_prefix=loose_prefix)
            if float(r_loose["fastNf"]) >= cfg.nf_threshold:
                out = _publish_arm_outputs(loose_prefix, final_prefix, r_loose)
                out["route"] = "FAST_LOOSE_HIT"
                out["probe_default_nf"] = r_fast["fastNf"]
                out["auto_wall_s"] = round(time.monotonic() - t0, 3)
                return out

        # Tier 2: Automatic fallback to strict full-sensitivity CM engine
        has_strict_dbs = bool(dbs.db1 or dbs.db2)
        if not has_strict_dbs and cfg.fallback_on_empty_strict_db:
            if r_loose is not None and loose_prefix is not None and float(r_loose["fastNf"]) > float(r_fast["fastNf"]):
                best_prefix, best_res = loose_prefix, r_loose
            else:
                best_prefix, best_res = fast_prefix, r_fast
            out = _publish_arm_outputs(best_prefix, final_prefix, best_res)
            out["route"] = "FAST_ONLY_NO_STRICT_DB"
            out["auto_wall_s"] = round(time.monotonic() - t0, 3)
            return out

        strict_dir = staging_root / "strict_cm"
        strict_dir.mkdir()
        strict_prefix = strict_dir / final_prefix.name
        r_strict = run_strict(query_fasta, dbs, cfg=cfg.strict_cfg, tools=tools, output_prefix=strict_prefix)
        out = _publish_arm_outputs(strict_prefix, final_prefix, r_strict)
        out["route"] = "STRICT_CM_FALLBACK"
        out["probe_default_nf"] = r_fast["fastNf"]
        if r_loose is not None:
            out["probe_loose_nf"] = r_loose["fastNf"]
        out["auto_wall_s"] = round(time.monotonic() - t0, 3)
        return out
    finally:
        shutil.rmtree(staging_root, ignore_errors=True)
