"""Adaptive two-tier router: fast GPU probe with automatic strict CM fallback.

Publishing contracts:
  1. Default (`allow_overwrite=False`, `versioned_publish=False`): single-writer clean-prefix
     publish; refuses any dirty prefix before launching.
  2. Transactional overwrite (`versioned_publish=True`, or when `allow_overwrite=True` with
     `versioned_publish=True`): writes all winning-arm artifacts + rewritten embedded paths +
     SHA-256 `manifest.json` inside an immutable versioned directory
     `.<stem>.releases/<release_id>/`, fsyncs directory contents, and performs ONE single
     atomic `os.replace` of `<stem>.current.json`. Prior immutable releases are NEVER unlinked
     during publish so slow concurrent readers bound to a release remain 100% safe.
  3. Consumers should call `load_verified_release(prefix)` to bind a release snapshot and
     verify every SHA-256 digest before reading outputs.
"""

from __future__ import annotations

import fcntl
import json
import os
import shutil
import tempfile
import time
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Sequence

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
    ".current.json",
)
_TEXT_REWRITE_SUFFIXES = (".contact.txt", ".stage_timings.tsv")


def _fsync_dir(dir_path: Path) -> None:
    fd = os.open(str(dir_path), os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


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


@contextmanager
def _prefix_writer_lock(prefix: Path) -> Iterator[None]:
    """Single-writer exclusive advisory lock covering overwrite check + publish for a prefix."""
    prefix.parent.mkdir(parents=True, exist_ok=True)
    lock_path = prefix.parent / f".{prefix.name}.writer.lock"
    fd = os.open(str(lock_path), os.O_CREAT | os.O_RDWR, 0o644)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        yield
    finally:
        try:
            fcntl.flock(fd, fcntl.LOCK_UN)
        finally:
            os.close(fd)


def load_verified_release(
    prefix: Path,
    expected_query_sha256: Optional[str] = None,
    required_roles: Sequence[str] = (".afa",),
) -> Dict[str, object]:
    """Read `<prefix>.current.json` (or `<prefix>.auto_manifest.json`) once and verify every digest.

    Strictly binds requested prefix, expected immutable releases root (`.<stem>.releases/<release_id>`),
    pointer <-> manifest prefix/release_id/release_dir/route/query_sha256 parity, required artifact
    roles, non-empty primary `.afa`, release-dir confinement, byte size, and SHA-256 of every file.
    """
    prefix = Path(prefix).resolve()
    expected_releases_root = (prefix.parent / f".{prefix.name}.releases").resolve()
    ptr_p = Path(f"{prefix}.current.json")
    expected_rel_id: Optional[str] = None
    expected_rel_dir: Optional[Path] = None
    if ptr_p.exists():
        ptr = json.loads(ptr_p.read_text())
        expected_rel_id = ptr.get("release_id")
        if not isinstance(expected_rel_id, str) or not expected_rel_id or "/" in expected_rel_id or expected_rel_id in (".", ".."):
            raise ValueError(f"Invalid release_id in pointer {ptr_p}: {expected_rel_id!r}")
        if "prefix" in ptr and Path(ptr["prefix"]).resolve() != prefix:
            raise ValueError(
                f"Cross-prefix pointer mismatch: requested={prefix} vs ptr.prefix={ptr['prefix']}"
            )
        expected_rel_dir = Path(ptr["release_dir"]).resolve()
        if expected_rel_dir.parent != expected_releases_root or expected_rel_dir.name != expected_rel_id:
            raise ValueError(
                f"Release dir {expected_rel_dir} is not bound to requested prefix {prefix} "
                f"(expected {expected_releases_root / expected_rel_id})"
            )
        man_p = (expected_rel_dir / "manifest.json").resolve()
        if "manifest_path" in ptr and Path(ptr["manifest_path"]).resolve() != man_p:
            raise ValueError(f"Pointer manifest_path mismatch: {ptr['manifest_path']} != {man_p}")
        if not man_p.exists():
            raise FileNotFoundError(f"Release manifest missing: {man_p}")
        actual_man_sha = sha256_file(man_p)
        if actual_man_sha != ptr["manifest_sha256"]:
            raise ValueError(
                f"Release manifest SHA-256 mismatch: {actual_man_sha} != {ptr['manifest_sha256']}"
            )
        manifest = json.loads(man_p.read_text())
        if manifest.get("release_id") != expected_rel_id:
            raise ValueError(
                f"Cross-generation release_id mismatch: ptr={expected_rel_id} vs manifest={manifest.get('release_id')}"
            )
        if Path(str(manifest.get("prefix", ""))).resolve() != prefix:
            raise ValueError(
                f"Cross-prefix manifest mismatch: requested={prefix} vs manifest.prefix={manifest.get('prefix')}"
            )
        if Path(str(manifest.get("release_dir", ""))).resolve() != expected_rel_dir:
            raise ValueError(
                f"Release dir mismatch between pointer and manifest: {expected_rel_dir} vs {manifest.get('release_dir')}"
            )
        if not isinstance(manifest.get("route"), str) or not manifest.get("route") or manifest.get("route") != ptr.get("route"):
            raise ValueError(
                f"Route mismatch between pointer and manifest: ptr={ptr.get('route')!r} vs manifest={manifest.get('route')!r}"
            )
        if expected_query_sha256 is not None:
            if manifest.get("query_sha256") != expected_query_sha256:
                raise ValueError(
                    f"Query SHA-256 mismatch in manifest: {manifest.get('query_sha256')} != {expected_query_sha256}"
                )
            if "query_sha256" in ptr and ptr.get("query_sha256") != expected_query_sha256:
                raise ValueError(
                    f"Query SHA-256 mismatch in pointer: {ptr.get('query_sha256')} != {expected_query_sha256}"
                )
    else:
        man_p = Path(f"{prefix}.auto_manifest.json")
        if not man_p.exists():
            raise FileNotFoundError(f"No release pointer or manifest found for prefix {prefix}")
        manifest = json.loads(man_p.read_text())
        if Path(str(manifest.get("prefix", ""))).resolve() != prefix:
            raise ValueError(
                f"Cross-prefix flat manifest mismatch: requested={prefix} vs manifest.prefix={manifest.get('prefix')}"
            )
        if not isinstance(manifest.get("route"), str) or not manifest.get("route"):
            raise ValueError(f"Missing route in manifest {man_p}")
        if expected_query_sha256 is not None and manifest.get("query_sha256") != expected_query_sha256:
            raise ValueError(
                f"Query SHA-256 mismatch in manifest: {manifest.get('query_sha256')} != {expected_query_sha256}"
            )

    verified_files: Dict[str, str] = {}
    for entry in manifest["files"]:
        suf = entry["suffix"]
        if suf in verified_files:
            raise ValueError(f"Duplicate artifact role '{suf}' in manifest {man_p}")
        fp = Path(entry["path"]).resolve()
        if expected_rel_dir is not None:
            if not fp.is_relative_to(expected_rel_dir):
                raise ValueError(f"Artifact path escapes immutable release_dir: {fp} not in {expected_rel_dir}")
            if not fp.name.startswith(prefix.name):
                raise ValueError(f"Artifact filename {fp.name} does not match prefix stem {prefix.name}")
        else:
            if fp.parent != prefix.parent or not fp.name.startswith(prefix.name):
                raise ValueError(f"Flat artifact {fp} is not bound to prefix {prefix}")
        if not fp.exists():
            raise FileNotFoundError(f"Published artifact missing: {fp}")
        if fp.stat().st_size != int(entry["bytes"]):
            raise ValueError(f"Size mismatch for {fp}: {fp.stat().st_size} != {entry['bytes']}")
        actual_sha = sha256_file(fp)
        if actual_sha != entry["sha256"]:
            raise ValueError(f"SHA-256 mismatch for {fp}: {actual_sha} != {entry['sha256']}")
        verified_files[suf] = str(fp)

    for role in required_roles:
        if role not in verified_files:
            raise ValueError(f"Manifest {man_p} missing required role {role!r}")
    if ".afa" not in verified_files or Path(verified_files[".afa"]).stat().st_size == 0:
        raise ValueError(f"Manifest {man_p} missing required non-empty primary .afa role")

    return {
        "prefix": str(prefix),
        "route": manifest["route"],
        "release_id": manifest.get("release_id"),
        "release_dir": manifest.get("release_dir"),
        "query_sha256": manifest.get("query_sha256"),
        "manifest_path": str(man_p),
        "files_by_suffix": verified_files,
        "manifest": manifest,
    }


def _publish_versioned_release(
    arm_prefix: Path,
    final_prefix: Path,
    res: Dict[str, object],
    route: str,
) -> Dict[str, object]:
    """Transactional immutable-directory publish with ONE single atomic `os.replace` of `<prefix>.current.json`.

    Prior immutable release directories are intentionally preserved (never unlinked during publish)
    so slow concurrent readers bound to an older snapshot remain 100% consistent.
    """
    final_prefix.parent.mkdir(parents=True, exist_ok=True)
    releases_root = final_prefix.parent / f".{final_prefix.name}.releases"
    releases_root.mkdir(parents=True, exist_ok=True)

    arm_dir = arm_prefix.parent
    arm_stem = arm_prefix.name
    arm_prefix_str = str(arm_prefix)

    winning: List[tuple[str, Path]] = []
    for src in sorted(arm_dir.iterdir()):
        if src.is_file() and src.name.startswith(arm_stem):
            winning.append((src.name[len(arm_stem) :], src))

    afa_candidates = [src for suf, src in winning if suf == ".afa"]
    if not afa_candidates or afa_candidates[0].stat().st_size == 0:
        raise RuntimeError(f"Winning arm {route} produced missing or empty primary .afa at {arm_prefix}.afa")

    release_id = f"r_{time.time_ns()}_{os.getpid()}"
    rel_dir = releases_root / release_id
    rel_prefix = rel_dir / final_prefix.name
    rel_prefix_str = str(rel_prefix)
    rel_dir.mkdir(parents=True, exist_ok=False)

    ptr_dst = Path(f"{final_prefix}.current.json")
    ptr_tmp = final_prefix.parent / f".{final_prefix.name}.current.json.tmp.{release_id}"
    pointer_replaced = False
    try:
        file_entries = []
        for suffix, src in winning:
            dst = Path(f"{rel_prefix}{suffix}")
            if suffix in _TEXT_REWRITE_SUFFIXES:
                raw_txt = src.read_text(errors="replace")
                dst.write_text(raw_txt.replace(arm_prefix_str, rel_prefix_str))
            else:
                shutil.copy2(src, dst)
            fd = os.open(str(dst), os.O_RDONLY)
            try:
                os.fsync(fd)
            finally:
                os.close(fd)
            file_entries.append({
                "suffix": suffix,
                "path": str(dst),
                "bytes": dst.stat().st_size,
                "sha256": sha256_file(dst),
            })

        man_path = rel_dir / "manifest.json"
        q_sha = res.get("query_sha256")
        man_obj = {
            "schema_version": 2,
            "publish_mode": "immutable_versioned",
            "route": route,
            "release_id": release_id,
            "release_dir": str(rel_dir),
            "prefix": str(final_prefix),
            "query_sha256": q_sha,
            "committed_at_ns": time.time_ns(),
            "files": file_entries,
        }
        with man_path.open("w") as mf:
            mf.write(json.dumps(man_obj, indent=2) + "\n")
            mf.flush()
            os.fsync(mf.fileno())
        _fsync_dir(rel_dir)
        _fsync_dir(releases_root)

        man_sha = sha256_file(man_path)
        ptr_obj = {
            "schema_version": 2,
            "prefix": str(final_prefix),
            "route": route,
            "release_id": release_id,
            "release_dir": str(rel_dir),
            "release_prefix": rel_prefix_str,
            "query_sha256": q_sha,
            "manifest_path": str(man_path),
            "manifest_sha256": man_sha,
            "committed_at_ns": man_obj["committed_at_ns"],
        }
        with ptr_tmp.open("w") as pf:
            pf.write(json.dumps(ptr_obj, indent=2) + "\n")
            pf.flush()
            os.fsync(pf.fileno())

        # SINGLE ATOMIC COMMIT POINT: replace `<prefix>.current.json`!
        os.replace(ptr_tmp, ptr_dst)
        pointer_replaced = True
        try:
            _fsync_dir(final_prefix.parent)
        except OSError as sync_err:
            # Pointer already replaced: NEVER delete rel_dir! Re-verify live pointer & report unverified durability.
            reread_rel_id = None
            reread_ok = False
            try:
                v_live = load_verified_release(final_prefix, expected_query_sha256=q_sha if isinstance(q_sha, str) else None)
                reread_rel_id = v_live.get("release_id")
                reread_ok = (reread_rel_id == release_id)
            except Exception:
                reread_ok = False
            raise RuntimeError(
                f"Pointer os.replace succeeded for {release_id} "
                f"(durability_status=UNVERIFIED_PARENT_DIR_FSYNC, reread_verified={reread_ok}, "
                f"live_release_id={reread_rel_id}) but parent dir fsync failed: {sync_err}. "
                "Do NOT assume rollback; new release directory preserved, re-read pointer before retrying."
            ) from sync_err
    except Exception:
        ptr_tmp.unlink(missing_ok=True)
        if not pointer_replaced:
            shutil.rmtree(rel_dir, ignore_errors=True)
        raise

    out = dict(res)
    for key in ("afa_path", "a3m_path", "cm_path", "dbn_path"):
        val = out.get(key)
        if isinstance(val, str) and val.startswith(arm_prefix_str):
            out[key] = f"{rel_prefix_str}{val[len(arm_prefix_str):]}"
    out["release_id"] = release_id
    out["release_dir"] = str(rel_dir)
    out["pointer_path"] = str(ptr_dst)
    out["manifest_path"] = str(man_path)
    out["published_files"] = [e["path"] for e in file_entries]
    return out


def _publish_clean_flat_outputs(
    arm_prefix: Path,
    final_prefix: Path,
    res: Dict[str, object],
    route: str,
) -> Dict[str, object]:
    """Single-writer clean-prefix flat publish (refuses dirty prefix upfront)."""
    final_prefix.parent.mkdir(parents=True, exist_ok=True)
    arm_dir = arm_prefix.parent
    arm_stem = arm_prefix.name
    arm_prefix_str = str(arm_prefix)
    final_prefix_str = str(final_prefix)

    winning: List[tuple[str, Path]] = []
    for src in sorted(arm_dir.iterdir()):
        if src.is_file() and src.name.startswith(arm_stem):
            winning.append((src.name[len(arm_stem) :], src))

    afa_candidates = [src for suf, src in winning if suf == ".afa"]
    if not afa_candidates or afa_candidates[0].stat().st_size == 0:
        raise RuntimeError(f"Winning arm {route} produced missing or empty primary .afa at {arm_prefix}.afa")

    nonce = f"{os.getpid()}_{time.time_ns()}"
    staged_pairs: List[tuple[Path, Path, str, int, str]] = []
    try:
        for suffix, src in winning:
            dst = Path(f"{final_prefix}{suffix}")
            tmp_dst = final_prefix.parent / f".{final_prefix.name}{suffix}.stage.{nonce}"
            if suffix in _TEXT_REWRITE_SUFFIXES:
                raw_txt = src.read_text(errors="replace")
                tmp_dst.write_text(raw_txt.replace(arm_prefix_str, final_prefix_str))
            else:
                shutil.copy2(src, tmp_dst)
            staged_pairs.append((tmp_dst, dst, suffix, tmp_dst.stat().st_size, sha256_file(tmp_dst)))

        manifest_dst = Path(f"{final_prefix}.auto_manifest.json")
        manifest_tmp = final_prefix.parent / f".{final_prefix.name}.auto_manifest.json.stage.{nonce}"
        manifest_obj = {
            "schema_version": 1,
            "publish_mode": "clean_flat",
            "route": route,
            "prefix": final_prefix_str,
            "query_sha256": res.get("query_sha256"),
            "committed_at_ns": time.time_ns(),
            "files": [
                {"suffix": suf, "path": str(dst), "bytes": sz, "sha256": fsha}
                for _, dst, suf, sz, fsha in staged_pairs
            ],
        }
        manifest_tmp.write_text(json.dumps(manifest_obj, indent=2) + "\n")
    except Exception:
        for tmp_dst, _, _, _, _ in staged_pairs:
            tmp_dst.unlink(missing_ok=True)
        (final_prefix.parent / f".{final_prefix.name}.auto_manifest.json.stage.{nonce}").unlink(missing_ok=True)
        raise

    for tmp_dst, dst, _, _, _ in staged_pairs:
        os.replace(tmp_dst, dst)
    os.replace(manifest_tmp, manifest_dst)

    out = dict(res)
    for key in ("afa_path", "a3m_path", "cm_path", "dbn_path"):
        val = out.get(key)
        if isinstance(val, str) and val.startswith(arm_prefix_str):
            out[key] = f"{final_prefix_str}{val[len(arm_prefix_str):]}"
    out["manifest_path"] = str(manifest_dst)
    out["published_files"] = [str(dst) for _, dst, _, _, _ in staged_pairs]
    return out


def _publish_arm_outputs(
    arm_prefix: Path,
    final_prefix: Path,
    res: Dict[str, object],
    route: str,
    versioned: bool = False,
) -> Dict[str, object]:
    if versioned:
        return _publish_versioned_release(arm_prefix, final_prefix, res, route=route)
    return _publish_clean_flat_outputs(arm_prefix, final_prefix, res, route=route)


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

    # Transactional overwrites ALWAYS use immutable versioned release + single pointer swap
    # serialized under a per-prefix single-writer advisory lock!
    use_versioned = bool(cfg.versioned_publish or cfg.allow_overwrite)
    q_sha = sha256_file(query_fasta) if query_fasta.exists() else None
    t0 = time.monotonic()

    with _prefix_writer_lock(final_prefix):
        if not cfg.allow_overwrite and not cfg.versioned_publish:
            dirty = [p for p in _find_managed_prefix_files(final_prefix) if p.stat().st_size > 0]
            if dirty:
                raise FileExistsError(
                    "Auto mode refuses to overwrite dirty output prefix "
                    f"(use unique new prefix, or set versioned_publish=True / allow_overwrite=True): {[str(p) for p in dirty]}"
                )

        staging_root = Path(tempfile.mkdtemp(prefix=f".{final_prefix.name}_auto_", dir=str(final_prefix.parent)))
        try:
            # Tier 1: Fast default probe (~5-20s) in its own isolated directory
            fast_dir = staging_root / "fast_default"
            fast_dir.mkdir()
            fast_prefix = fast_dir / final_prefix.name
            r_fast = run_fast(query_fasta, dbs, cfg=cfg.fast_cfg, tools=tools, output_prefix=fast_prefix)
            r_fast["query_sha256"] = q_sha
            if float(r_fast["fastNf"]) >= cfg.nf_threshold:
                out = _publish_arm_outputs(fast_prefix, final_prefix, r_fast, route="FAST_DEFAULT_HIT", versioned=use_versioned)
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
                r_loose["query_sha256"] = q_sha
                if float(r_loose["fastNf"]) >= cfg.nf_threshold:
                    out = _publish_arm_outputs(loose_prefix, final_prefix, r_loose, route="FAST_LOOSE_HIT", versioned=use_versioned)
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
                out = _publish_arm_outputs(best_prefix, final_prefix, best_res, route="FAST_ONLY_NO_STRICT_DB", versioned=use_versioned)
                out["route"] = "FAST_ONLY_NO_STRICT_DB"
                out["auto_wall_s"] = round(time.monotonic() - t0, 3)
                return out

            strict_dir = staging_root / "strict_cm"
            strict_dir.mkdir()
            strict_prefix = strict_dir / final_prefix.name
            r_strict = run_strict(query_fasta, dbs, cfg=cfg.strict_cfg, tools=tools, output_prefix=strict_prefix)
            r_strict["query_sha256"] = q_sha
            out = _publish_arm_outputs(strict_prefix, final_prefix, r_strict, route="STRICT_CM_FALLBACK", versioned=use_versioned)
            out["route"] = "STRICT_CM_FALLBACK"
            out["probe_default_nf"] = r_fast["fastNf"]
            if r_loose is not None:
                out["probe_loose_nf"] = r_loose["fastNf"]
            out["auto_wall_s"] = round(time.monotonic() - t0, 3)
            return out
        finally:
            shutil.rmtree(staging_root, ignore_errors=True)
