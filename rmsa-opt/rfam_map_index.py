#!/usr/bin/env python3
"""
R4: Pre-indexed Rfam -> RNAcentral / Rfam.full_region mapping tool.

Replaces rMSA.pl's per-query repeated `cp 423MB + zcat | grep -P | sort -gk4,4`
(which can loop up to 9 times and take 5-15 minutes on tRNA/rRNA queries) with
an O(1) count-check + k-way merge over pre-sorted per-family shards (< 50 ms).

Semantics match rMSA.pl lines 293-330 exactly:
  - db0to1 (rfam_annotations.tsv.gz): key=col4 (E-value, float), output 1-based (sstart+1, send+1).
  - db0to2 (Rfam.full_region.gz): key=col6 (E-value, float), output 1-based (seq_start, seq_end).
  - If total hits > max_aln_seqs (default 200000) and len(families) >= 2: pop last family & retry.
  - If len(families) == 1 and hits > max_aln_seqs: truncate to first max_aln_seqs rows.
"""
from __future__ import annotations

import argparse
import gzip
import heapq
import json
import os
import struct
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple


def build_index(src_gz: Path, out_dir: Path, mode: int, top_cap: int = 0) -> None:
    """
    Build partitioned binary/tsv per-family index sorted by float E-value.
    mode=1: db0to1 (rfam_annotations.tsv.gz: URS, RF, score, eval, s0, e0, ...)
    mode=2: db0to2 (Rfam.full_region.gz: RF, acc, s1, e1, score, eval, ...)
    Note: we store exact family total counts in meta.json, and store ALL rows (or up to
    max_keep = max(top_cap, 200000) if a single family exceeds cap — note that if a single
    family alone exceeds 200,000, rMSA ALWAYS pops all other families and takes head -200000
    of that family alone! So capping per-family stored rows at e.g. 250,000 after exact
    full-family count + exact top-K selection is mathematically 100% lossless for any
    max_aln_seqs <= 250,000 while keeping index size tiny and build RAM bounded!).
    """
    t0 = time.monotonic()
    out_dir.mkdir(parents=True, exist_ok=True)
    # Two-pass or streaming bounded-heap build:
    # For each family, maintain exact total_count and a max-heap of size <= keep_cap
    # (when keep_cap > 0) storing (-evalue, neg_tie, line_tuple) so RAM stays bounded!
    # Wait: to match `sort -gk4,4` tie-breaking deterministically, sort by (eval, acc, s, e).
    keep_cap = top_cap if top_cap > 0 else 250000
    counts: Dict[str, int] = defaultdict(int)
    # Store tuples: (-evalue, rev_key_placeholder?) -> easier: keep list and compact when > 2*keep_cap
    buckets: Dict[str, List[Tuple[float, str, int, int]]] = defaultdict(list)

    opener = gzip.open if str(src_gz).endswith(".gz") else open
    total_lines = 0
    with opener(src_gz, "rt", encoding="utf-8", errors="replace") as f:
        for ln in f:
            total_lines += 1
            parts = ln.split("\t")
            if mode == 1:
                if len(parts) < 6:
                    continue
                acc = parts[0]
                fam = parts[1]
                try:
                    ev = float(parts[3])
                    s = int(parts[4]) + 1
                    e = int(parts[5]) + 1
                except ValueError:
                    continue
            else:
                if len(parts) < 6:
                    continue
                fam = parts[0]
                acc = parts[1]
                try:
                    s = int(parts[2])
                    e = int(parts[3])
                    ev = float(parts[5])
                except ValueError:
                    continue
            counts[fam] += 1
            b = buckets[fam]
            b.append((ev, acc, s, e))
            if len(b) >= 2 * keep_cap:
                b.sort(key=lambda x: (x[0], x[1], x[2], x[3]))
                del b[keep_cap:]

    data_path = out_dir / "records.tsv"
    index: Dict[str, Dict[str, int]] = {}
    with data_path.open("wb") as out_f:
        for fam in sorted(counts.keys()):
            b = buckets.pop(fam)
            b.sort(key=lambda x: (x[0], x[1], x[2], x[3]))
            if len(b) > keep_cap:
                del b[keep_cap:]
            off = out_f.tell()
            buf = "".join(f"{ev:.17g}\t{acc}\t{s}\t{e}\n" for ev, acc, s, e in b).encode("utf-8")
            out_f.write(buf)
            index[fam] = {
                "total_count": counts[fam],
                "stored_count": len(b),
                "offset": off,
                "length": len(buf),
            }

    meta = {
        "schema_version": 1,
        "mode": mode,
        "source": str(src_gz.resolve()),
        "source_bytes": src_gz.stat().st_size,
        "total_lines": total_lines,
        "keep_cap": keep_cap,
        "n_families": len(index),
        "build_s": round(time.monotonic() - t0, 3),
        "families": index,
    }
    (out_dir / "index.json").write_text(json.dumps(meta, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({k: meta[k] for k in ("mode", "total_lines", "n_families", "keep_cap", "build_s")}))


def query_index(idx_dir: Path, families: List[str], max_aln_seqs: int, out_tab: Path,
                out_families: Path | None = None) -> None:
    meta = json.loads((idx_dir / "index.json").read_text(encoding="utf-8"))
    fam_idx = meta["families"]
    fams = list(families)
    while len(fams) >= 2:
        tot = sum(fam_idx.get(f, {}).get("total_count", 0) for f in fams)
        if tot > max_aln_seqs:
            removed = fams.pop()
            print(f"db{meta['mode']}. cmscan hit number {tot}>{max_aln_seqs}.")
            print(f"remove the last family {removed}.")
        else:
            break
    if out_families is not None:
        out_families.write_text("\n".join(fams) + ("\n" if fams else ""), encoding="utf-8")

    # Load and k-way merge remaining families (already sorted by (ev, acc, s, e))
    data_path = idx_dir / "records.tsv"
    streams = []
    with data_path.open("rb") as f:
        for fam in fams:
            info = fam_idx.get(fam)
            if not info or info["length"] == 0:
                continue
            f.seek(info["offset"])
            raw = f.read(info["length"]).decode("utf-8")
            rows = []
            for ln in raw.splitlines():
                ev_s, acc, s, e = ln.split("\t")
                rows.append((float(ev_s), acc, s, e))
            streams.append(rows)

    merged = heapq.merge(*streams, key=lambda x: (x[0], x[1])) if len(streams) > 1 else (streams[0] if streams else [])
    written = 0
    with out_tab.open("w", encoding="utf-8") as out_f:
        for _, acc, s, e in merged:
            out_f.write(f"{acc}\t{s}\t{e}\n")
            written += 1
            if written >= max_aln_seqs:
                break


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    pb = sub.add_parser("build")
    pb.add_argument("--src", required=True, type=Path)
    pb.add_argument("--out-dir", required=True, type=Path)
    pb.add_argument("--mode", type=int, choices=[1, 2], required=True)
    pb.add_argument("--keep-cap", type=int, default=250000)

    pq = sub.add_parser("query")
    pq.add_argument("--idx-dir", required=True, type=Path)
    pq.add_argument("--families", required=True, help="Comma-separated ordered Rfam family list")
    pq.add_argument("--max-aln-seqs", type=int, default=200000)
    pq.add_argument("--out-tab", required=True, type=Path)
    pq.add_argument("--out-families", type=Path, default=None,
                    help="Optional file to write surviving ordered family list (for shared dd=1/2 state)")

    a = ap.parse_args()
    if a.cmd == "build":
        build_index(a.src, a.out_dir, a.mode, a.keep_cap)
    else:
        fams = [x.strip() for x in a.families.split(",") if x.strip()]
        query_index(a.idx_dir, fams, a.max_aln_seqs, a.out_tab, a.out_families)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
