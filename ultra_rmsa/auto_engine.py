"""Adaptive two-tier router: fast GPU probe with automatic strict CM fallback."""

from __future__ import annotations

import json
import os
import shutil
import tempfile
import time
from dataclasses import replace
from pathlib import Path
from typing import Dict, List, Optional

from .config import AutoConfig, DatabaseConfig, ToolPaths
from .fast_engine import run_fast
from .strict_engine import run_strict
from .utils import sha256_file

_MANAGED_STATIC_SUFFIXES = (
    ".afa",
    ".a3m",
    ".cm",
    ".dbn",
    ".db.gz",
    ".db0.gz",
    ".db1.gz",
    ".db2.gz",
    ".cmsearch.afa.gz",
    ".cmsearch.1.afa.gz",
    ".cmsearch.2.afa.gz",
    ".a.afa.gz",
    ".b.afa.gz",
    ".contact.txt",
    ".stage_timings.tsv",
    ".auto_manifest.json",
)
_TEXT_REWRITE_SUFFIXES = (".contact.txt", ".stage_timings.tsv")


def _find_managed_prefix_files(prefix: Path) -> List[Path]:
    """Return all existing managed output artifacts associated with prefix."""
    parent = prefix.parent
    if not parent.exists():
        return []
    found = set()
    for suf in _MANAGED_STATIC_SUFFIXES:
        p = Path(f"{prefix}{suf}")
        if p.exists():
            found.add(p)
    for pat in (f"{prefix.name}.b*.cm", f"{prefix.name}.cmsearch.b*.afa.gz"):
        for p in parent.glob(pat):
            if p.is_file():
                found.add(p)
    return sorted(found)


def _publish_arm_outputs(
    arm_prefix: Path,
    final_prefix: Path,
    res: Dict[str, object],
    route: str,
) -> Dict[str, object]:
    """Verify, rewrite embedded staging paths, stage sibling temps, and commit winning arm outputs.

    Prevents cross-run mixed-arm files (e.g. stale .a3m left next to new strict .afa),
    rewrites embedded staging paths in .contact.txt / .stage_timings.tsv, and writes a
    commit manifest (.auto_manifest.json) last after atomic os.replace of all staged files.
    """
    final_prefix.parent.mkdir(parents=True, exist_ok=True)
    arm_dir = arm_prefix.parent
    arm_stem = arm_prefix.name
    arm_prefix_str = str(arm_prefix)
    final_prefix_str = str(final_prefix)

    # 1. Collect winning arm files
    winning: List[tuple[str, Path]] = []
    for src in sorted(arm_dir.iterdir()):
        if src.is_file() and src.name.startswith(arm_stem):
            suffix = src.name[len(arm_stem) :]
            winning.append((suffix, src))

    afa_candidates = [src for suf, src in winning if suf == ".afa"]
    if not afa_candidates or afa_candidates[0].stat().st_size == 0:
        raise RuntimeError(f"Winning arm {route} produced missing or empty primary .afa at {arm_prefix}.afa")

    # 2. Prepare all target payloads in sibling temp files BEFORE mutating any live target
    nonce = f"{os.getpid()}_{time.time_ns()}"
    staged_pairs: List[tuple[Path, Path, str, int, str]] = []
    new_target_paths = set()
    try:
        for suffix, src in winning:
            dst = Path(f"{final_prefix}{suffix}")
            tmp_dst = final_prefix.parent / f".{final_prefix.name}{suffix}.stage.{nonce}"
            if suffix in _TEXT_REWRITE_SUFFIXES:
                raw_txt = src.read_text(errors="replace")
                rewritten = raw_txt.replace(arm_prefix_str, final_prefix_str)
                tmp_dst.write_text(rewritten)
            else:
                shutil.copy2(src, tmp_dst)
            fsha = sha256_file(tmp_dst)
            fsize = tmp_dst.stat().st_size
            staged_pairs.append((tmp_dst, dst, suffix, fsize, fsha))
            new_target_paths.add(dst)

        # Build release manifest in a sibling temp file BEFORE touching live targets
        manifest_dst = Path(f"{final_prefix}.auto_manifest.json")
        manifest_tmp = final_prefix.parent / f".{final_prefix.name}.auto_manifest.json.stage.{nonce}"
        manifest_obj = {
            "schema_version": 1,
            "route": route,
            "prefix": final_prefix_str,
            "committed_at_ns": time.time_ns(),
            "files": [
                {"suffix": suf, "path": str(dst), "bytes": sz, "sha256": fsha}
                for _, dst, suf, sz, fsha in staged_pairs
            ],
        }
        manifest_tmp.write_text(json.dumps(manifest_obj, indent=2) + "\n")
        new_target_paths.add(manifest_dst)
    except Exception:
        # Clean up staged temp files on any pre-commit error; live files untouched!
        for tmp_dst, _, _, _, _ in staged_pairs:
            tmp_dst.unlink(missing_ok=True)
        (final_prefix.parent / f".{final_prefix.name}.auto_manifest.json.stage.{nonce}").unlink(missing_ok=True)
        raise

    # 3. Commit: atomically replace every staged target, remove stale prior-run managed siblings,
    #    then atomically commit manifest last.
    prior_managed = _find_managed_prefix_files(final_prefix)
    for tmp_dst, dst, _, _, _ in staged_pairs:
        os.replace(tmp_dst, dst)
    for stale in prior_managed:
        if stale not in new_target_paths:
            stale.unlink(missing_ok=True)
    os.replace(manifest_tmp, manifest_dst)

    out = dict(res)
    for key in ("afa_path", "a3m_path", "cm_path", "dbn_path"):
        val = out.get(key)
        if isinstance(val, str) and val.startswith(arm_prefix_str):
            out[key] = f"{final_prefix_str}{val[len(arm_prefix_str):]}"
    out["manifest_path"] = str(manifest_dst)
    out["published_files"] = [str(dst) for _, dst, _, _, _ in staged_pairs]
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
    final_prefix.parent.mkdir(parents=True, exist_ok=True)

    if not cfg.allow_overwrite:
        dirty = [p for p in _find_managed_prefix_files(final_prefix) if p.stat().st_size > 0]
        if dirty:
            raise FileExistsError(
                "Auto mode refuses to overwrite dirty output prefix "
                f"(set allow_overwrite=True to replace atomically): {[str(p) for p in dirty]}"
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
            out = _publish_arm_outputs(fast_prefix, final_prefix, r_fast, route="FAST_DEFAULT_HIT")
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
                out = _publish_arm_outputs(loose_prefix, final_prefix, r_loose, route="FAST_LOOSE_HIT")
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
            out = _publish_arm_outputs(best_prefix, final_prefix, best_res, route="FAST_ONLY_NO_STRICT_DB")
            out["route"] = "FAST_ONLY_NO_STRICT_DB"
            out["auto_wall_s"] = round(time.monotonic() - t0, 3)
            return out

        strict_dir = staging_root / "strict_cm"
        strict_dir.mkdir()
        strict_prefix = strict_dir / final_prefix.name
        r_strict = run_strict(query_fasta, dbs, cfg=cfg.strict_cfg, tools=tools, output_prefix=strict_prefix)
        out = _publish_arm_outputs(strict_prefix, final_prefix, r_strict, route="STRICT_CM_FALLBACK")
        out["route"] = "STRICT_CM_FALLBACK"
        out["probe_default_nf"] = r_fast["fastNf"]
        if r_loose is not None:
            out["probe_loose_nf"] = r_loose["fastNf"]
        out["auto_wall_s"] = round(time.monotonic() - t0, 3)
        return out
    finally:
        shutil.rmtree(staging_root, ignore_errors=True)
